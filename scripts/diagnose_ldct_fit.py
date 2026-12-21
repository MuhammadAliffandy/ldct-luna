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
    parser.add_argument("--steps", type=int)
    parser.add_argument("--convergence", action="store_true",
                        help="Fit only the 16-channel U-Net, with cosine learning-rate decay")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.steps is None:
        args.steps = 2000 if args.convergence else 400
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
              "convergence": args.convergence, "max_steps": args.steps,
              "learning_rate": "cosine 1e-3 to 1e-5" if args.convergence else "constant 1e-3",
              "interpretation": "A successful fit checks optimization capacity on seen patches. It does not establish validation improvement."}

    def save():
        temporary = report_path.with_suffix(".partial.json")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False))
        temporary.replace(report_path)

    save()
    architectures = ("wide_residual_unet3d",) if args.convergence else ("wide_residual_unet3d", "fullres_resnet3d")
    selected = sorted(train, key=lambda item: item["patient_id"])[:3]
    for row in selected:
        if interrupted[0] or time.monotonic() >= deadline:
            break
        x, y = (v.to(device) for v in sampler.sample(row, np.random.default_rng(1234)))
        input_mae = F.l1_loss(x, y).item() * 1000
        for architecture in architectures:
            if interrupted[0] or time.monotonic() >= deadline:
                break
            torch.manual_seed(42)
            model = build_model(architecture).to(device)
            with torch.no_grad():
                identity_mae = F.l1_loss(model(x), x).item() * 1000
            if identity_mae > 0.001:
                raise ValueError("Residual identity initialization check failed")
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=args.steps, eta_min=1e-5
            ) if args.convergence else None
            best = input_mae
            steps = 0
            case = {"patient_id": row["patient_id"], "architecture": architecture,
                    "steps": 0, "input_patch_mae_hu": input_mae, "identity_init_mae_hu": identity_mae,
                    "best_seen_patch_mae_hu": best, "training_patch_reduction_percent": 0,
                    "curve": [], "completed": False}
            report["cases"].append(case)
            save()
            for step in range(args.steps):
                if interrupted[0] or time.monotonic() >= deadline:
                    break
                optimizer.zero_grad(set_to_none=True)
                result = model(x)
                loss = F.l1_loss(result, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                steps = step + 1
                with torch.no_grad():
                    mae = F.l1_loss(model(x).clamp(-1, 1), y).item() * 1000
                best = min(best, mae)
                if steps % 25 == 0 or steps == args.steps:
                    case.update(steps=steps, best_seen_patch_mae_hu=best,
                                training_patch_reduction_percent=100 * (1 - best / input_mae) if input_mae else None)
                    case["curve"].append({"step": steps, "mae_hu": mae, "best_mae_hu": best,
                                          "learning_rate": optimizer.param_groups[0]["lr"]})
                    save()
                    print(f"{row['patient_id']} {architecture} {steps}/{args.steps} best training-patch MAE={best:.3f} HU", flush=True)
                if input_mae > 0 and best <= 0.1 * input_mae:
                    break
            reduction = 100 * (1 - best / input_mae) if input_mae else None
            case.update(steps=steps, best_seen_patch_mae_hu=best, training_patch_reduction_percent=reduction,
                        completed=steps == args.steps or (input_mae > 0 and best <= 0.1 * input_mae))
            save()
            print(json.dumps({key: value for key, value in case.items() if key != "curve"}), flush=True)
            del optimizer, model
    complete = len(report["cases"]) == len(selected) * len(architectures) and all(case["completed"] for case in report["cases"])
    report["state"] = "interrupted" if interrupted[0] else "complete" if complete else "budget_exhausted"
    report["signal"] = interrupted[0]
    save()
    print(f"Diagnostic report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
