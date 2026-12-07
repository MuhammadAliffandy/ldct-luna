"""Small 3D residual U-Net pilot for matched TCIA low/full-dose image pairs."""

import argparse
from collections import OrderedDict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import signal
import time

import numpy as np
import SimpleITK as sitk
import torch
from torch import nn
import torch.nn.functional as F


class ResidualUNet3D(nn.Module):
    def __init__(self):
        super().__init__()
        def block(inputs, outputs):
            return nn.Sequential(nn.Conv3d(inputs, outputs, 3, padding=1), nn.GroupNorm(4, outputs), nn.SiLU(),
                                 nn.Conv3d(outputs, outputs, 3, padding=1), nn.GroupNorm(4, outputs), nn.SiLU())
        self.enc1, self.enc2 = block(1, 8), block(8, 16)
        self.bridge, self.dec2, self.dec1 = block(16, 32), block(48, 16), block(24, 8)
        self.output = nn.Conv3d(8, 1, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x):
        a = self.enc1(x)
        b = self.enc2(F.avg_pool3d(a, 2))
        c = self.bridge(F.avg_pool3d(b, 2))
        d = self.dec2(torch.cat([F.interpolate(c, size=b.shape[-3:], mode="trilinear", align_corners=False), b], 1))
        e = self.dec1(torch.cat([F.interpolate(d, size=a.shape[-3:], mode="trilinear", align_corners=False), a], 1))
        return x + self.output(e)


def read_pairs(manifest, smoke):
    with manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("No matched pairs. Stage full-dose images, inventory, convert all, and prepare pairs first.")
    patients = {}
    for row in rows:
        if not row.get("patient_id") or row.get("split") not in {"train", "val"}:
            raise ValueError("Every pair needs a patient_id and train/val split")
        if patients.setdefault(row["patient_id"], row["split"]) != row["split"]:
            raise ValueError("Patient leakage between training and validation")
        for key in ("low_image", "full_image"):
            path = Path(row[key]).expanduser()
            path = path if path.is_absolute() else manifest.parent / path
            if not path.is_file():
                raise FileNotFoundError(path)
            row[key] = str(path)
        if Path(row["low_image"]).resolve() == Path(row["full_image"]).resolve():
            raise ValueError("Low-dose and full-dose cannot point to the same file")
    if smoke:
        return rows, []
    train, val = [r for r in rows if r["split"] == "train"], [r for r in rows if r["split"] == "val"]
    if not train or not val:
        raise ValueError("Need separate train/val patients. Use --smoke-test only for a pipeline/overfit check without validation.")
    return train, val


class PatchSampler:
    def __init__(self, shape):
        self.shape = tuple(shape)
        self.cache = OrderedDict()

    def sample(self, row, rng):
        key = (row["low_image"], row["full_image"])
        if key not in self.cache:
            a, b = sitk.ReadImage(key[0]), sitk.ReadImage(key[1])
            if a.GetSize() != b.GetSize() or any(not np.allclose(getattr(a, f)(), getattr(b, f)(), rtol=0, atol=1e-4)
                    for f in ("GetSpacing", "GetOrigin", "GetDirection")):
                raise ValueError("Pair geometry changed or mismatched; registration must be reviewed")
            if a.GetDimension() != 3 or a.GetNumberOfComponentsPerPixel() != 1:
                raise ValueError("Expected scalar 3D images")
            arrays = []
            for image in (a, b):
                volume = np.clip(sitk.GetArrayFromImage(image).astype(np.float32), -1000, 1000) / 1000
                padding = [(0, max(0, needed - n)) for n, needed in zip(volume.shape, self.shape)]
                arrays.append(np.pad(volume, padding, constant_values=-1))
            self.cache[key] = arrays
            while len(self.cache) > 2:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        a, b = self.cache[key]
        for _ in range(5):
            slices = tuple(slice(start, start + needed) for start, needed in
                           ((int(rng.integers(0, n - needed + 1)), needed) for n, needed in zip(a.shape, self.shape)))
            x, y = a[slices], b[slices]
            if np.mean(x > -0.95) > 0.05:
                break
        return torch.from_numpy(x.copy())[None, None], torch.from_numpy(y.copy())[None, None]


def evaluate(model, rows, sampler, device, stop=None):
    model.eval()
    rng = np.random.default_rng(1234)
    errors, baseline, l1 = [], [], []
    with torch.no_grad():
        for row in rows:
            for _ in range(4):
                if stop and stop():
                    return {"validation_incomplete": True, "validation_patches": len(errors)}
                x, y = (v.to(device) for v in sampler.sample(row, rng))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    result = model(x)
                result = result.float().clamp(-1, 1)
                errors.append(F.mse_loss(result, y).item())
                baseline.append(F.mse_loss(x, y).item())
                l1.append(F.l1_loss(result, y).item() * 1000)
    psnr = lambda values: 10 * math.log10(4 / max(float(np.mean(values)), 1e-12))
    return {"val_patch_mae_hu": float(np.mean(l1)), "val_patch_psnr_db": psnr(errors),
            "input_patch_psnr_db": psnr(baseline), "validation_patches": len(errors)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--patch", type=int, nargs=3, default=[64, 128, 128], metavar=("Z", "Y", "X"))
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-at", type=float, default=0, help="UTC Unix timestamp for graceful checkpoint-and-stop")
    parser.add_argument("--patches-per-pair", type=int, default=1, help="Reuse a loaded pair for this many consecutive random patches")
    args = parser.parse_args()
    if min(args.patch) < 4 or args.epochs < 1 or args.steps < 1 or args.lr <= 0 or args.patches_per_pair < 1:
        parser.error("patch dimensions >=4, epochs/steps/lr >0 required")
    train, val = read_pairs(args.manifest.expanduser().resolve(), args.smoke_test)
    fingerprint = hashlib.sha256(json.dumps(sorted(train + val, key=lambda r: (r.get("low_uid", ""), r["low_image"])), sort_keys=True).encode()).hexdigest()
    interrupted = [False]
    def request_stop(signum, frame):
        interrupted[0] = True
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    def stop():
        return interrupted[0] or bool(args.stop_at and time.time() >= args.stop_at)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This pilot configuration requires a CUDA GPU with BF16 support (DGX H100)")
    torch.manual_seed(42)
    random.seed(42)
    rng = np.random.default_rng(42)
    device = torch.device("cuda")
    model = ResidualUNet3D().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    args.output = args.output.expanduser().resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    latest = args.output / "latest.pth"
    start, best = 0, -math.inf
    if args.resume:
        state = torch.load(latest, map_location=device, weights_only=False)
        if state["smoke_test"] != args.smoke_test:
            raise ValueError("Use separate output directories for smoke and validation runs")
        if state.get("manifest_fingerprint") not in (None, fingerprint):
            raise ValueError("Resume manifest differs from the checkpoint; start a new output run")
        if state.get("manifest_fingerprint") is None and not args.smoke_test:
            raise ValueError("Legacy checkpoint lacks manifest provenance; do not resume for validation")
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        start, best = state["epoch"], state["best_val_psnr"]
    sampler = PatchSampler(args.patch)
    (args.output / "config.json").write_text(json.dumps({**vars(args), "task": "paired_3d_denoising",
        "architecture": "small_residual_unet3d", "train_pairs": len(train), "val_pairs": len(val),
        "normalization": "HU clipped [-1000,1000], divided by 1000", "seed": 42,
        "manifest_fingerprint": fingerprint, "train_patient_ids": sorted({r["patient_id"] for r in train}),
        "val_patient_ids": sorted({r["patient_id"] for r in val})}, default=str, indent=2))
    for index in range(start, args.epochs):
        if stop():
            print("Stop requested before epoch; existing checkpoints retained", flush=True)
            break
        model.train()
        losses = []
        for step in range(args.steps):
            if stop():
                break
            if step % args.patches_per_pair == 0:
                row = train[int(rng.integers(len(train)))]
            x, y = (v.to(device) for v in sampler.sample(row, rng))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = model(x)
                loss = F.l1_loss(prediction.float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item() * 1000)
            print(f"epoch {index+1}/{args.epochs} step {step+1}/{args.steps} ({100*(step+1)/args.steps:.0f}%) train_MAE_HU={losses[-1]:.3f}", flush=True)
        if not losses:
            break
        complete = len(losses) == args.steps
        metrics = {"epoch": index + 1, "epoch_complete": complete, "steps_completed": len(losses),
                   "mode": "smoke_no_validation" if args.smoke_test else "patient_split_validation",
                   "train_patch_mae_hu": float(np.mean(losses))}
        if val and not stop():
            metrics.update(evaluate(model, val, sampler, device, stop))
        improved = "val_patch_psnr_db" in metrics and metrics["val_patch_psnr_db"] > best
        if improved:
            best = metrics["val_patch_psnr_db"]
        state = {"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                 "epoch": index + 1 if complete else index, "epoch_complete": complete,
                 "steps_completed_in_epoch": len(losses), "manifest_fingerprint": fingerprint,
                 "best_val_psnr": best, "smoke_test": args.smoke_test,
                 "architecture": "small_residual_unet3d", "normalization": "HU_clip_1000_div_1000"}
        temp = args.output / "latest.partial.pth"
        torch.save(state, temp)
        temp.replace(latest)
        if improved:
            torch.save(state, args.output / "best.pth")
        with (args.output / "metrics.jsonl").open("a") as handle:
            handle.write(json.dumps(metrics) + "\n")
        print(json.dumps(metrics), flush=True)
        if stop():
            print("Deadline/signal reached; latest checkpoint saved", flush=True)
            break


if __name__ == "__main__":
    main()
