"""Run and resume a bounded validation-only LDCT loss experiment queue."""

import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_ldct_overnight import idle_gpu


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--hours", type=float, default=12)
    parser.add_argument("--study", choices=("edges", "restoration"), default="edges")
    args = parser.parse_args()
    if not 0 < args.hours <= 48:
        parser.error("--hours must be greater than zero and at most 48")
    baseline = args.baseline.resolve(strict=True)
    session = args.session.expanduser().resolve()
    session.mkdir(parents=True, exist_ok=True)
    lock = (session / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = baseline / "training_manifest.csv"
    from train_ldct_denoising import read_pairs
    train, val = read_pairs(manifest, smoke=False)
    if len({r["patient_id"] for r in train}) != 35 or len({r["patient_id"] for r in val}) != 8:
        raise ValueError("Expected frozen 35/8 training/validation split")
    config = json.loads((baseline / "model/config.json").read_text())
    if config["architecture"] != "wide_residual_unet3d" or config.get("hard_patch_fraction", 0) != 0:
        raise ValueError("Choose the original 16-channel L1 baseline")
    queue_config = {"baseline": str(baseline), "manifest": manifest.read_text(),
                    "edge_weights": [0.5, 1.0, 2.0], "epochs": 100, "steps": 200}
    if args.study == "restoration":
        queue_config = {"baseline": str(baseline), "manifest": manifest.read_text(),
                        "architectures": ["plain_unet3d", "fullres_resnet3d"], "epochs": 100, "steps": 200}
    config_path = session / "queue_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != queue_config:
        raise ValueError("Queue inputs changed")
    config_path.write_text(json.dumps(queue_config, indent=2))
    deadline = time.time() + args.hours * 3600
    repo = Path(__file__).resolve().parent
    child = None
    stopping = False
    results = []

    def status(state, **values):
        data = {"state": state, "updated_at": datetime.now().astimezone().isoformat(),
                "results": results, **values}
        temp = session / "status.partial.json"
        temp.write_text(json.dumps(data, indent=2))
        temp.replace(session / "status.json")
        print(state, values, flush=True)

    def stop(signum, frame):
        nonlocal stopping
        stopping = True
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def run(command, log, env):
        nonlocal child
        with log.open("a") as handle:
            handle.write(json.dumps(command) + "\n")
            handle.flush()
            child = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT,
                                     env=env, start_new_session=True)
            terminating = None
            while child.poll() is None:
                if (stopping or time.time() >= deadline) and terminating is None:
                    os.killpg(child.pid, signal.SIGTERM)
                    terminating = time.monotonic()
                if terminating is not None and time.monotonic() - terminating > 90:
                    os.killpg(child.pid, signal.SIGKILL)
                time.sleep(1)
            rc = child.returncode
            child = None
        if rc:
            status("interrupted", returncode=rc, log=str(log))
            raise SystemExit(rc if rc > 0 else 128 - rc)
        if stopping or time.time() >= deadline:
            status("paused_at_budget", log=str(log))
            raise SystemExit(0)

    def get_gpu():
        selection = os.environ.get("LDCT_GPU", "auto")
        while not stopping and time.time() < deadline:
            snapshot = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu",
                 "--format=csv,noheader,nounits"],
                check=True, capture_output=True, text=True, timeout=15,
            ).stdout
            visible = os.environ.get("CUDA_VISIBLE_DEVICES")
            allowed = None if visible is None else {item.strip() for item in visible.split(",")}
            eligible = []
            for line in snapshot.splitlines():
                index, uuid, memory, utilization = (item.strip() for item in line.split(","))
                if selection != "auto" and selection not in {index, uuid}:
                    continue
                if allowed is None or allowed & {index, uuid}:
                    eligible.append(index)
            if not eligible:
                status("gpu_selection_unavailable", requested_gpu=selection,
                       cuda_visible_devices=visible, gpu_snapshot=snapshot)
                raise SystemExit("Requested GPU is missing or excluded by CUDA_VISIBLE_DEVICES")
            gpu = idle_gpu(selection)
            if gpu is not None:
                return gpu
            status("waiting_for_gpu", requested_gpu=selection, cuda_visible_devices=visible,
                   requirement="Used memory <2048 MiB and utilization <20%",
                   gpu_snapshot=snapshot)
            time.sleep(30)
        status("paused_at_budget")
        raise SystemExit(0)

    def evaluate(run_dir, destination):
        report = destination / "evaluation_report.json"
        if destination.exists():
            if report.exists() and json.loads(report.read_text()).get("state") in {"complete", "complete_with_warnings"}:
                return json.loads(report.read_text())
            if not report.exists():
                destination.rename(destination.with_name(destination.name + f"_partial_{time.time_ns()}"))
        status("evaluating", run_dir=str(run_dir))
        device = os.environ.get("LDCT_EVAL_DEVICE", "cuda")
        if device not in {"cuda", "cpu"}:
            raise ValueError("LDCT_EVAL_DEVICE must be cuda or cpu")
        gpu = get_gpu() if device == "cuda" else ""
        run([sys.executable, "-I", "-u", str(repo / "evaluate_ldct_run.py"),
             "--run-dir", str(run_dir), "--output", str(destination),
             "--infer-missing", "--gpu", gpu, "--patch", "64", "160", "160",
             "--device", device, "--resume-output"],
            destination.with_suffix(".log"), {**os.environ, "CUDA_VISIBLE_DEVICES": gpu})
        return json.loads(report.read_text())

    status("evaluating_baseline")
    base_report = evaluate(baseline, session / "baseline_eval")
    base_metric = base_report["patient_means"]["all_voxels"]
    input_mae = base_metric["input"]["mae_hu"]["mean"]
    base_mae = base_metric["denoised"]["mae_hu"]["mean"]
    cache = config.get("cache_dir") or str(baseline / "model/volume_cache")
    candidates = (
        [(name, name, 0.0) for name in queue_config["architectures"]]
        if args.study == "restoration"
        else [(f"edge_{weight:g}", "wide_residual_unet3d", weight) for weight in queue_config["edge_weights"]]
    )
    for label, architecture, weight in candidates:
        if stopping or time.time() >= deadline:
            break
        candidate = session / label
        candidate.mkdir(exist_ok=True)
        candidate_manifest = candidate / "training_manifest.csv"
        if candidate_manifest.exists():
            candidate_train, candidate_val = read_pairs(candidate_manifest, smoke=False)
            if candidate_train != train or candidate_val != val:
                raise ValueError("Candidate manifest contents changed")
        else:
            candidate_manifest.write_bytes(manifest.read_bytes())
        model = candidate / "model"
        model.mkdir(exist_ok=True)
        report_path = candidate / "evaluation/evaluation_report.json"
        if not report_path.exists():
            gpu = get_gpu()
            command = [sys.executable, "-I", "-u", str(repo / "train_ldct_denoising.py"),
                       "--manifest", str(candidate_manifest), "--output", str(model),
                       "--architecture", architecture, "--edge-weight", str(weight),
                       "--epochs", "100", "--steps", "200", "--lr", "0.0001",
                       "--patch", "64", "128", "128", "--patches-per-pair", "8",
                       "--cache-dir", cache, "--stop-at", str(deadline)]
            if (model / "latest.pth").exists():
                command.append("--resume")
            status("training", candidate=label, edge_weight=weight, gpu=gpu)
            run(command, candidate / "training.log", {**os.environ, "CUDA_VISIBLE_DEVICES": gpu})
            if not (model / "best.pth").exists():
                status("incomplete_training", candidate=str(candidate))
                return
        report = evaluate(candidate, candidate / "evaluation")
        baseline_rows = read_pairs(session / "baseline_eval/training_manifest.csv", smoke=False)
        candidate_rows = read_pairs(candidate / "evaluation/training_manifest.csv", smoke=False)
        if baseline_rows != candidate_rows or report["protocol"] != base_report["protocol"]:
            status("failed", error="Evaluation manifest contents or protocol differ")
            raise ValueError("Evaluation manifest contents or protocol differ")
        def source_hashes(evaluation):
            return {
                (case["patient_id"], case["low_uid"]): (
                    case["files"]["input"]["sha256"], case["files"]["reference"]["sha256"]
                ) for case in evaluation["cases"]
            }
        if source_hashes(report) != source_hashes(base_report):
            status("failed", error="Validation source volumes differ")
            raise ValueError("Validation source volumes differ")
        mae = report["patient_means"]["all_voxels"]["denoised"]["mae_hu"]["mean"]
        reduction = 100 * (1 - mae / input_mae)
        results.append({"candidate": label, "edge_weight": weight, "mae_hu": mae, "mae_reduction_percent": reduction,
                        "delta_vs_baseline_hu": mae - base_mae, "report": str(report_path)})
        (session / "comparison.txt").write_text(
            f"Baseline MAE {base_mae:.3f} HU. 80% target <= {input_mae * 0.2:.3f} HU\n" +
            "\n".join(f"{r['candidate']} MAE={r['mae_hu']:.3f} HU "
                      f"reduction={r['mae_reduction_percent']:.2f}% "
                      f"delta={r['delta_vs_baseline_hu']:+.3f} HU" for r in results) + "\n")
        status("evaluated", target_met=reduction >= 80)
        if reduction >= 80:
            break
    status("complete" if results and (results[-1]["mae_reduction_percent"] >= 80 or len(results) == len(candidates))
           else "paused_at_budget")


if __name__ == "__main__":
    main()
