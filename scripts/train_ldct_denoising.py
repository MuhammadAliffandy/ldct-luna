"""Small 3D residual U-Net pilot for matched TCIA low/full-dose image pairs."""

import argparse
from collections import OrderedDict
from contextlib import nullcontext
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import sys
import time

if __name__ == "__main__":
    print(f"Training process boot: pid={os.getpid()} python={sys.executable}", flush=True)
    import resource
    print(f"Process limits: cpu={resource.getrlimit(resource.RLIMIT_CPU)} address_space={resource.getrlimit(resource.RLIMIT_AS)}", flush=True)
    for name in ("memory.max", "memory.current", "memory.events"):
        resource_path = Path("/sys/fs/cgroup") / name
        if resource_path.is_file():
            try:
                print(f"cgroup {name}: {resource_path.read_text().strip()}", flush=True)
            except OSError as error:
                print(f"cgroup {name}: unavailable ({error})", flush=True)

import numpy as np
import SimpleITK as sitk
import torch
from torch import nn
import torch.nn.functional as F


ARCHITECTURE_WIDTHS = {"small_residual_unet3d": 8, "wide_residual_unet3d": 16, "wider_residual_unet3d": 24}
ARCHITECTURE_WIDTHS.update(plain_unet3d=16, fullres_resnet3d=16)


class ResidualUNet3D(nn.Module):
    def __init__(self, width=8, normalize=True):
        super().__init__()
        def block(inputs, outputs):
            return nn.Sequential(nn.Conv3d(inputs, outputs, 3, padding=1),
                                 nn.GroupNorm(4, outputs) if normalize else nn.Identity(), nn.SiLU(),
                                 nn.Conv3d(outputs, outputs, 3, padding=1),
                                 nn.GroupNorm(4, outputs) if normalize else nn.Identity(), nn.SiLU())
        self.enc1, self.enc2 = block(1, width), block(width, 2 * width)
        self.bridge = block(2 * width, 4 * width)
        self.dec2, self.dec1 = block(6 * width, 2 * width), block(3 * width, width)
        self.output = nn.Conv3d(width, 1, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x):
        a = self.enc1(x)
        b = self.enc2(F.avg_pool3d(a, 2))
        c = self.bridge(F.avg_pool3d(b, 2))
        d = self.dec2(torch.cat([F.interpolate(c, size=b.shape[-3:], mode="trilinear", align_corners=False), b], 1))
        e = self.dec1(torch.cat([F.interpolate(d, size=a.shape[-3:], mode="trilinear", align_corners=False), a], 1))
        return x + self.output(e)


class FullResolutionResNet3D(nn.Module):
    """3D restoration adaptation with scaled residual blocks and no downsampling."""

    def __init__(self, width=16, blocks=8):
        super().__init__()
        self.input = nn.Conv3d(1, width, 3, padding=1)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Conv3d(width, width, 3, padding=1), nn.ReLU(),
                          nn.Conv3d(width, width, 3, padding=1))
            for _ in range(blocks)
        ])
        self.output = nn.Conv3d(width, 1, 3, padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x):
        features = self.input(x)
        for block in self.blocks:
            features = features + 0.1 * block(features)
        return x + self.output(features)


def build_model(architecture):
    width = ARCHITECTURE_WIDTHS[architecture]
    if architecture == "fullres_resnet3d":
        return FullResolutionResNet3D(width)
    return ResidualUNet3D(width, normalize=architecture != "plain_unet3d")


def read_pairs(manifest, smoke, *, test_only=False):
    with manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("No matched pairs. Stage full-dose images, inventory, convert all, and prepare pairs first.")
    if test_only and not smoke:
        raise ValueError("Test manifest loading is for evaluation only")
    allowed_splits = {"test"} if test_only else {"train", "val"}
    patients = {}
    for row in rows:
        if not (row.get("patient_id") or "").strip() or row.get("split") not in allowed_splits:
            raise ValueError(f"Every pair needs a patient_id and a split from {sorted(allowed_splits)}")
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
    def __init__(self, shape, cache_dir=None):
        self.shape = tuple(shape)
        self.cache = OrderedDict()
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def header(path):
        reader = sitk.ImageFileReader()
        reader.SetFileName(str(path))
        reader.ReadImageInformation()
        if reader.GetDimension() != 3 or reader.GetNumberOfComponents() != 1:
            raise ValueError("Expected scalar 3D images")
        return reader

    def open_volume(self, path):
        path = Path(path)
        target = None
        if self.cache_dir:
            stat = path.stat()
            signature = f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
            target = self.cache_dir / (hashlib.sha256(signature.encode()).hexdigest() + ".npy")
            if target.exists():
                return np.load(target, mmap_mode="r", allow_pickle=False)
        print(f"Loading one source volume: {path.name}", flush=True)
        image = sitk.ReadImage(str(path))
        volume = sitk.GetArrayFromImage(image)
        del image
        if target is None:
            return volume
        temporary = target.with_name(target.stem + f".{os.getpid()}.partial.npy")
        np.save(temporary, volume, allow_pickle=False)
        del volume
        temporary.replace(target)
        return np.load(target, mmap_mode="r", allow_pickle=False)

    def sample(self, row, rng, challenging_rng=None):
        key = (row["low_image"], row["full_image"])
        if key not in self.cache:
            # Evict before allocating the next pair; disk-backed arrays remain
            # read-only and normalization is limited to each sampled patch.
            while len(self.cache) >= (2 if self.cache_dir else 1):
                self.cache.popitem(last=False)
            print(f'Opening pair for patient {row["patient_id"]}', flush=True)
            a, b = self.header(key[0]), self.header(key[1])
            if a.GetSize() != b.GetSize() or any(not np.allclose(getattr(a, f)(), getattr(b, f)(), rtol=0, atol=1e-4)
                    for f in ("GetSpacing", "GetOrigin", "GetDirection")):
                raise ValueError("Pair geometry changed or mismatched; registration must be reviewed")
            self.cache[key] = [self.open_volume(path) for path in key]
        self.cache.move_to_end(key)
        a, b = self.cache[key]

        def draw_patch(generator):
            for _ in range(5):
                slices = tuple(
                    slice(start, start + needed)
                    for start, needed in (
                        (int(generator.integers(0, max(0, n - needed) + 1)), needed)
                        for n, needed in zip(a.shape, self.shape)
                    )
                )
                patches = []
                for volume in (a, b):
                    tile = np.array(volume[slices], dtype=np.float32, copy=True)
                    padding = [(0, needed - n) for n, needed in zip(tile.shape, self.shape)]
                    if any(end for _, end in padding):
                        tile = np.pad(tile, padding, constant_values=-1000)
                    if not np.isfinite(tile).all():
                        raise ValueError(f'Non-finite CT values for patient {row["patient_id"]}')
                    np.clip(tile, -1000, 1000, out=tile)
                    tile /= 1000
                    patches.append(tile)
                if np.mean(patches[0] > -0.95) > 0.05:
                    break
            return patches

        x, y = draw_patch(rng)
        if challenging_rng is not None:
            def score(low, full):
                mask = full > -0.95
                if np.mean(mask) <= 0.05 or np.mean(low > -0.95) <= 0.05:
                    return -math.inf
                return np.mean(np.abs(low[mask] - full[mask]))

            best_score = score(x, y)
            for _ in range(2):
                low, full = draw_patch(challenging_rng)
                candidate_score = score(low, full)
                if candidate_score > best_score:
                    x, y, best_score = low, full, candidate_score
        return torch.from_numpy(x)[None, None], torch.from_numpy(y)[None, None]


def amp_context(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()


def atomic_checkpoint(path, state):
    temporary = path.with_suffix(".partial.pth")
    torch.save(state, temporary)
    temporary.replace(path)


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
                with amp_context(device):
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
    parser.add_argument("--architecture", choices=ARCHITECTURE_WIDTHS, default="small_residual_unet3d")
    parser.add_argument("--mse-weight", type=float, default=0.0,
                        help="Weight of normalized MSE added to L1")
    parser.add_argument("--hard-patch-fraction", type=float, default=0.0,
                        help="Fraction of training steps using the hardest of three sampled patches")
    parser.add_argument("--edge-weight", type=float, default=0.0,
                        help="Extra L1 weight on reference differences of at least 100 HU per voxel")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-at", type=float, default=0, help="UTC Unix timestamp for graceful checkpoint-and-stop")
    parser.add_argument("--patches-per-pair", type=int, default=1, help="Reuse a loaded pair for this many consecutive random patches")
    parser.add_argument("--cache-dir", type=Path, help="Disk-backed raw volume cache; default OUTPUT/volume_cache")
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda", help="CPU supports local diagnostic tests")
    args = parser.parse_args()
    if min(args.patch) < 4 or args.epochs < 1 or args.steps < 1 or args.lr <= 0 or args.patches_per_pair < 1 or args.checkpoint_every < 1:
        parser.error("patch dimensions >=4, epochs/steps/lr >0 required")
    if not math.isfinite(args.mse_weight) or args.mse_weight < 0:
        parser.error("--mse-weight must be finite and nonnegative")
    if not 0 <= args.hard_patch_fraction <= 1:
        parser.error("--hard-patch-fraction must be between 0 and 1")
    if not math.isfinite(args.edge_weight) or args.edge_weight < 0:
        parser.error("--edge-weight must be finite and nonnegative")
    train, val = read_pairs(args.manifest.expanduser().resolve(), args.smoke_test)
    print(f"Manifest ready: {len(train)} train pairs, {len(val)} validation pairs", flush=True)
    fingerprint = hashlib.sha256(json.dumps(sorted(train + val, key=lambda r: (r.get("low_uid", ""), r["low_image"])), sort_keys=True).encode()).hexdigest()
    interrupted = [None]
    def request_stop(signum, frame):
        interrupted[0] = signum
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    def stop():
        return interrupted[0] is not None or bool(args.stop_at and time.time() >= args.stop_at)
    if args.device == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("This pilot configuration requires a CUDA GPU with BF16 support (DGX H100)")
    torch.manual_seed(42)
    random.seed(42)
    rng = np.random.default_rng(42)
    challenging_rng = np.random.default_rng(43)
    device = torch.device(args.device)
    print(f"Initializing model on {device}", flush=True)
    model = build_model(args.architecture).to(device)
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
        if state.get("mse_weight", 0.0) != args.mse_weight:
            raise ValueError("Resume requires the same MSE weight as the checkpoint")
        if state.get("architecture", "small_residual_unet3d") != args.architecture:
            raise ValueError("Resume requires the same architecture as the checkpoint")
        if state.get("hard_patch_fraction", 0.0) != args.hard_patch_fraction:
            raise ValueError("Resume requires the same hard patch fraction as the checkpoint")
        if state.get("edge_weight", 0.0) != args.edge_weight:
            raise ValueError("Resume requires the same edge weight as the checkpoint")
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        start, best = state["epoch"], state["best_val_psnr"]
    cache_dir = args.cache_dir.expanduser().resolve() if args.cache_dir else args.output / "volume_cache"
    sampler = PatchSampler(args.patch, cache_dir)
    (args.output / "config.json").write_text(json.dumps({**vars(args), "task": "paired_3d_denoising",
        "train_pairs": len(train), "val_pairs": len(val),
        "normalization": "HU clipped [-1000,1000], divided by 1000", "seed": 42,
        "manifest_fingerprint": fingerprint, "train_patient_ids": sorted({r["patient_id"] for r in train}),
        "val_patient_ids": sorted({r["patient_id"] for r in val})}, default=str, indent=2))
    def checkpoint(epoch, step, complete, validation_complete=False):
        return {"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch+1 if complete else epoch, "epoch_complete": complete,
                "steps_completed_in_epoch": step, "manifest_fingerprint": fingerprint,
                "validation_complete": validation_complete, "best_val_psnr": best, "smoke_test": args.smoke_test,
                "mse_weight": args.mse_weight,
                "hard_patch_fraction": args.hard_patch_fraction,
                "edge_weight": args.edge_weight,
                "architecture": args.architecture, "normalization": "HU_clip_1000_div_1000"}
    for index in range(start, args.epochs):
        if stop():
            print("Stop requested before epoch; existing checkpoints retained", flush=True)
            break
        model.train()
        losses = []
        hard_patch_steps = 0
        for step in range(args.steps):
            if stop():
                break
            if step % args.patches_per_pair == 0:
                row = train[int(rng.integers(len(train)))]
            use_hard_patch = args.hard_patch_fraction > 0 and challenging_rng.random() < args.hard_patch_fraction
            hard_patch_steps += int(use_hard_patch)
            x, y = (v.to(device) for v in sampler.sample(row, rng, challenging_rng if use_hard_patch else None))
            optimizer.zero_grad(set_to_none=True)
            with amp_context(device):
                prediction = model(x).float()
                mae = F.l1_loss(prediction, y)
                loss = mae
                if args.edge_weight:
                    with torch.no_grad():
                        edge = torch.zeros_like(y)
                        for axis in (2, 3, 4):
                            delta = torch.diff(y, dim=axis).abs()
                            left = [slice(None)] * y.ndim
                            right = left.copy()
                            left[axis], right[axis] = slice(None, -1), slice(1, None)
                            edge[tuple(left)] = torch.maximum(edge[tuple(left)], delta)
                            edge[tuple(right)] = torch.maximum(edge[tuple(right)], delta)
                        weights = 1 + args.edge_weight * (edge >= 0.1).float()
                    loss = ((prediction - y).abs() * weights).sum() / weights.sum()
                if args.mse_weight:
                    loss = loss + args.mse_weight * F.mse_loss(prediction, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(mae.item() * 1000)
            print(f"epoch {index+1}/{args.epochs} step {step+1}/{args.steps} ({100*(step+1)/args.steps:.0f}%) train_MAE_HU={losses[-1]:.3f}", flush=True)
            if step == 0 or (step+1) % args.checkpoint_every == 0:
                atomic_checkpoint(latest, checkpoint(index, step+1, False))
        if not losses:
            break
        complete = len(losses) == args.steps
        metrics = {"epoch": index + 1, "epoch_complete": complete, "steps_completed": len(losses),
                   "hard_patch_steps": hard_patch_steps,
                   "mode": "smoke_no_validation" if args.smoke_test else "patient_split_validation",
                   "train_patch_mae_hu": float(np.mean(losses)), "stop_signal": interrupted[0],
                   "deadline_reached": bool(args.stop_at and time.time() >= args.stop_at)}
        atomic_checkpoint(latest, checkpoint(index, len(losses), complete))
        if val and not stop():
            metrics.update(evaluate(model, val, sampler, device, stop))
        improved = "val_patch_psnr_db" in metrics and metrics["val_patch_psnr_db"] > best
        if improved:
            best = metrics["val_patch_psnr_db"]
        state = checkpoint(index, len(losses), complete, not val or "val_patch_psnr_db" in metrics)
        atomic_checkpoint(latest, state)
        if improved:
            atomic_checkpoint(args.output / "best.pth", state)
        with (args.output / "metrics.jsonl").open("a") as handle:
            handle.write(json.dumps(metrics) + "\n")
        print(json.dumps(metrics), flush=True)
        if stop():
            if interrupted[0] is not None:
                print(f"Signal {interrupted[0]} received; latest checkpoint saved", flush=True)
                raise SystemExit(128 + interrupted[0])
            print("Deadline reached; latest checkpoint saved", flush=True)
            break


if __name__ == "__main__":
    main()
