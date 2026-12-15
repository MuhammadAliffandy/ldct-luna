#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ldct_python="${LDCT_PYTHON:-$HOME/raid/Clara/envs/ldct-cpython/bin/python}"
source_run="$(cd "${1:?Usage: bash scripts/compare_ldct_loss.sh BASELINE_RUN}" && pwd)"
[[ -f "$source_run/model/best.pth" && -f "$source_run/training_manifest.csv" ]]

if [[ $# == 1 ]]; then
    output="$(mktemp -d "$(dirname "$source_run")/loss_comparison_XXXXXXXX")"
    nohup setsid --wait bash "$repo/scripts/compare_ldct_loss.sh" "$source_run" "$output" \
        </dev/null >"$output/progress.log" 2>&1 &
    echo "Launcher PID: $!"
    echo "Progress: tail -F '$output/progress.log'"
    echo "Comparison: $output/comparison.txt"
    exit 0
fi

output="$2"
candidate="$output/candidate"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
gpu="$("$ldct_python" -I -c 'import sys; sys.path.insert(0, sys.argv[1]); from run_ldct_overnight import idle_gpu; print(idle_gpu("1") or "")' "$repo/scripts")"
if [[ "$gpu" != 1 ]]; then
    echo "GPU 1 is busy or unavailable."
    exit 1
fi
export CUDA_VISIBLE_DEVICES="$gpu"

exec 9>"$source_run/resume.lock"
flock -n 9 || { echo "Baseline run is still writing checkpoints."; exit 1; }
exec 8>"$(dirname "$source_run")/gpu1_loss_comparison.lock"
flock -n 8 || { echo "Another loss comparison is active on GPU 1."; exit 1; }

evaluate() {
    "$ldct_python" -I -u "$repo/scripts/evaluate_ldct_run.py" \
        --run-dir "$1" --output "$2" --infer-missing --gpu 1
}

echo "Evaluating L1 baseline on full validation volumes."
evaluate "$source_run" "$output/baseline_eval"

echo "Training L1 + 0.25 MSE candidate on GPU 1."
mkdir -p "$candidate"
cp "$source_run/training_manifest.csv" "$candidate/training_manifest.csv"
"$ldct_python" -I -u "$repo/scripts/train_ldct_denoising.py" \
    --manifest "$candidate/training_manifest.csv" --output "$candidate/model" \
    --epochs 100 --steps 200 --lr 1e-4 --patch 64 128 128 --patches-per-pair 8 \
    --cache-dir "$source_run/model/volume_cache" --mse-weight 0.25

echo "Evaluating candidate on the same full validation volumes."
evaluate "$candidate" "$output/candidate_eval"

"$ldct_python" -I - "$output" <<'PY' | tee "$output/comparison.txt"
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
baseline, candidate = (
    json.loads((root / name / "evaluation_report.json").read_text())
    for name in ("baseline_eval", "candidate_eval")
)
if baseline["manifest_sha256"] != candidate["manifest_sha256"]:
    raise SystemExit("Validation manifests differ.")
if len(baseline["validation_patient_ids"]) != 8:
    raise SystemExit("Expected eight validation patients.")
print(f"Best checkpoint epochs: baseline={baseline['checkpoint_epoch']}, candidate={candidate['checkpoint_epoch']}")
for region in ("all_voxels", "reference_gt_minus950_hu"):
    print(f"\n{region}")
    print(f"{'Metric':<12} {'Input LDCT':>12} {'L1':>12} {'L1 + MSE':>12} {'Delta vs L1':>12}")
    base = baseline["patient_means"][region]
    tuned = candidate["patient_means"][region]
    for metric in ("psnr_db", "mae_hu", "rmse_hu"):
        raw, old, new = (model[metric]["mean"] for model in (base["input"], base["denoised"], tuned["denoised"]))
        print(f"{metric:<12} {raw:12.3f} {old:12.3f} {new:12.3f} {new - old:+12.3f}")
PY
