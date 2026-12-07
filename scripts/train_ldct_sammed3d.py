"""Fine-tune SAM-Med3D's mask decoder on reviewed LDCT image/mask pairs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import sys

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.services.sam_med3d_engine import SAMMed3DEngine


def read_pairs(path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("The training manifest is empty")
    patients = {}
    for row in rows:
        if not row.get("label", "").strip():
            raise ValueError(f'Missing reviewed label for {row.get("series_uid", "unknown")}; fill the manifest first')
        if not row.get("patient_id") or row.get("split") not in {"train", "val"}:
            raise ValueError("Each row needs patient_id and split=train or val")
        previous = patients.setdefault(row["patient_id"], row["split"])
        if previous != row["split"]:
            raise ValueError(f'Patient leakage across train/val: {row["patient_id"]}')
        for column in ("image", "label"):
            candidate = Path(row[column]).expanduser()
            if not candidate.is_absolute():
                candidate = path.parent / candidate
            if not candidate.is_file():
                raise FileNotFoundError(candidate)
            row[column] = str(candidate)
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    if not train or not val:
        raise ValueError("Need train and val patients. Adjust splits by patient or convert more cases.")
    return train, val


def sample(engine, row, training):
    image = sitk.ReadImage(row["image"])
    label = sitk.ReadImage(row["label"])
    if (image.GetSize() != label.GetSize()
            or not np.allclose(image.GetSpacing(), label.GetSpacing())
            or not np.allclose(image.GetOrigin(), label.GetOrigin())
            or not np.allclose(image.GetDirection(), label.GetDirection())):
        raise ValueError(f'Image/label geometry mismatch: {row["series_uid"]}')
    array = sitk.GetArrayFromImage(label)
    if not np.isin(array, [0, 1]).all():
        raise ValueError("Expected a binary mask with values 0 and 1")
    foreground = np.argwhere(array > 0)
    if not len(foreground):
        raise ValueError(f'Empty mask: {row["label"]}')
    point = foreground[random.randrange(len(foreground)) if training else len(foreground) // 2]
    _, subject, image_roi, point_xyz = engine._prepare_roi(image, tuple(point))
    mask_xyz = np.ascontiguousarray(array.transpose(2, 1, 0)).astype(np.uint8)
    target = engine.tio.LabelMap(tensor=torch.from_numpy(mask_xyz).unsqueeze(0),
                                 affine=engine._sitk_affine_ras(image))
    target = engine.tio.Resample(subject.image)(target).data.unsqueeze(0).float().to(engine.device)
    if target.sum().item() == 0:
        raise ValueError("Target disappeared at 1.5 mm spacing; review this label or choose a finer-resolution model")
    coords = torch.as_tensor(point_xyz.reshape(1, 1, 3), dtype=torch.float32, device=engine.device)
    return image_roi, target, coords


def epoch(engine, rows, optimizer, scaler, training):
    model = engine.model
    model.eval()
    model.mask_decoder.train(training)
    order = rows.copy()
    if training:
        random.shuffle(order)
    losses, dices = [], []
    for i, row in enumerate(order, 1):
        image, target, point = sample(engine, row, training)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.autocast("cuda", dtype=torch.bfloat16):
            with torch.no_grad():
                embedding = model.image_encoder(image)
                sparse, dense = model.prompt_encoder(
                    points=[point, torch.ones((1, 1), dtype=torch.long, device=engine.device)],
                    boxes=None, masks=torch.zeros((1, 1, 32, 32, 32), device=engine.device))
            logits, _ = model.mask_decoder(image_embeddings=embedding,
                image_pe=model.prompt_encoder.get_dense_pe(), sparse_prompt_embeddings=sparse,
                dense_prompt_embeddings=dense, multimask_output=False)
            logits = F.interpolate(logits.float(), size=target.shape[-3:], mode="trilinear", align_corners=False)
            probability = logits.sigmoid()
            soft_dice = (2 * (probability * target).sum() + 1e-5) / (probability.sum() + target.sum() + 1e-5)
            loss = F.binary_cross_entropy_with_logits(logits, target) + 1 - soft_dice
        if training:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        with torch.no_grad():
            binary = probability > 0.5
            dice = (2 * (binary * target).sum() + 1e-5) / (binary.sum() + target.sum() + 1e-5)
        losses.append(loss.item())
        dices.append(dice.item())
        print(f'{"train" if training else "val"} {i}/{len(order)} ({100*i/len(order):.1f}%) loss={loss.item():.4f} dice={dice.item():.4f}', flush=True)
    return float(np.mean(losses)), float(np.mean(dices))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/ldct_sammed3d"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.lr <= 0:
        parser.error("epochs and lr must be positive")
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    train, val = read_pairs(args.manifest.expanduser().resolve())
    if not torch.cuda.is_available():
        raise RuntimeError("Use the DGX GPU environment with CUDA-enabled PyTorch")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This DGX setup requires BF16 support (H100 supports it)")
    args.output = args.output.expanduser()
    args.output.mkdir(parents=True, exist_ok=True)
    latest = args.output / "latest.pth"
    source = latest if args.resume else args.checkpoint.expanduser()
    engine = SAMMed3DEngine(source)
    for parameter in engine.model.parameters():
        parameter.requires_grad_(False)
    for parameter in engine.model.mask_decoder.parameters():
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW(engine.model.mask_decoder.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    start, best = 0, -1.0
    if args.resume:
        state = torch.load(source, map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer_state_dict"])
        start, best = state["epoch"], state["best_val_dice"]
    (args.output / "run_config.json").write_text(json.dumps({**vars(args), "train_cases": len(train), "val_cases": len(val),
        "target": "mask_decoder", "metric": "Dice within prompted 128^3 ROI; not whole-volume detection"}, default=str, indent=2))
    for index in range(start, args.epochs):
        train_loss, train_dice = epoch(engine, train, optimizer, scaler, True)
        val_loss, val_dice = epoch(engine, val, optimizer, scaler, False)
        improved = val_dice > best
        best = max(best, val_dice)
        state = {"model_state_dict": engine.model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                 "epoch": index + 1, "best_val_dice": best}
        temporary = args.output / "latest.partial.pth"
        torch.save(state, temporary)
        temporary.replace(latest)
        if improved:
            torch.save(state, args.output / "best.pth")
        metrics = {"epoch": index + 1, "train_loss": train_loss, "train_dice": train_dice,
                   "val_loss": val_loss, "val_dice": val_dice}
        with (args.output / "metrics.jsonl").open("a") as handle:
            handle.write(json.dumps(metrics) + "\n")
        print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
