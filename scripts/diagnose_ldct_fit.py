"""Bounded fixed-training-patch fit diagnostic; results are not validation scores."""

import argparse
import json
from pathlib import Path
import signal
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_ldct_overnight import idle_gpu
from train_ldct_denoising import PatchSampler, build_model, read_pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--minutes", type=float, default=30)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if not 0 < args.minutes <= 30 or args.steps < 1:
        parser.error("Use at most 30 minutes and a positive step count")
    args.session.mkdir(parents=True, exist_ok=True)
    report_path = args.session / "fit_report.json"
    if report_path.exists():
        raise SystemExit(f"Existing diagnosis: {report_path}")
    train, _ = read_pairs(args.baseline / "training_manifest.csv", smoke=False)
    deadline = time.monotonic() + args.minutes * 60
    interrupted = [None]
    signal.signal(signal.SIGTERM, lambda signum, frame: interrupted.__setitem__(0, signum))
    signal.signal(signal.SIGINT, lambda signum, frame: interrupted.__setitem__(0, signum))
    if args.device == "cuda":
        import os
        while True:
            gpu = idle_gpu(os.environ.get("LDCT_GPU", "auto"))
            if gpu is not None:
                os.environ["CUDA_VISIBLE_DEVICES"] = gpu
                break
            print("Waiting for an idle allocated GPU", flush=True)
            if interrupted[0] or time.monotonic() >= deadline:
                raise SystemExit("No GPU acquired within diagnostic budget")
            time.sleep(10)
    torch.set_num_threads(8)
    device = torch.device(args.device)
    sampler = PatchSampler((32, 64, 64), args.baseline / "model/volume_cache")
    report = {"state": "running", "role": "Training-patch overfit diagnostic only",
              "patch_zyx": [32, 64, 64], "cases": [],
              "interpretation": "A successful fit checks optimization capacity on seen patches. It does not establish validation improvement."}

    def save():
        temporary = report_path.with_suffix(".partial.json")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False))
        temporary.replace(report_path)

    save()
    for row in sorted(train, key=lambda item: item["patient_id"])[:3]:
        if interrupted[0] or time.monotonic() >= deadline:
            break
        x, y = (v.to(device) for v in sampler.sample(row, np.random.default_rng(1234)))
        input_mae = F.l1_loss(x, y).item() * 1000
        for architecture in ("wide_residual_unet3d", "fullres_resnet3d"):
            if interrupted[0] or time.monotonic() >= deadline:
                break
            torch.manual_seed(42)
            model = build_model(architecture).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0)
            best = input_mae
            steps = 0
            for step in range(args.steps):
                if interrupted[0] or time.monotonic() >= deadline:
                    break
                optimizer.zero_grad(set_to_none=True)
                result = model(x)
                loss = F.l1_loss(result, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
                optimizer.step()
                steps = step + 1
                with torch.no_grad():
                    mae = F.l1_loss(model(x).clamp(-1, 1), y).item() * 1000
                best = min(best, mae)
                if steps % 25 == 0:
                    print(f"{row['patient_id']} {architecture} {steps}/{args.steps} best training-patch MAE={best:.3f} HU", flush=True)
                if input_mae > 0 and best <= 0.1 * input_mae:
                    break
            reduction = 100 * (1 - best / input_mae) if input_mae else None
            report["cases"].append({"patient_id": row["patient_id"], "architecture": architecture,
                                    "steps": steps, "input_patch_mae_hu": input_mae,
                                    "best_seen_patch_mae_hu": best, "training_patch_reduction_percent": reduction})
            save()
            print(json.dumps(report["cases"][-1]), flush=True)
            del optimizer, model
    report["state"] = "interrupted" if interrupted[0] else "complete" if len(report["cases"]) == 6 else "budget_exhausted"
    report["signal"] = interrupted[0]
    save()
    print(f"Diagnostic report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
