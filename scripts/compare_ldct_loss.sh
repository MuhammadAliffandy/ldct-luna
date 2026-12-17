#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ldct_python="${LDCT_PYTHON:-$HOME/raid/Clara/envs/ldct-cpython/bin/python}"
source_run="$(cd "${1:?Usage: bash scripts/compare_ldct_loss.sh BASELINE_RUN [--wide-patch | --wide-model | --wider-model | --hard-patches | --resume-hard-patches JOB_DIR]}" && pwd)"
[[ -f "$source_run/model/best.pth" && -f "$source_run/training_manifest.csv" ]]
runs_root="$(dirname "$source_run")"
if [[ "${source_run##*/}" == candidate ]]; then
    runs_root="$(dirname "$runs_root")"
fi

if [[ "${2:-}" != "--worker" ]]; then
    resume=0
    case "${2:-}" in
        "") experiment=loss ;;
        --wide-patch) experiment=wide_patch ;;
        --wide-model) experiment=wide_model ;;
        --wider-model) experiment=wider_model ;;
        --hard-patches) experiment=hard_patches ;;
        --resume-hard-patches)
            experiment=hard_patches
            output="$(cd "${3:?Pass the interrupted hard-patches job directory}" && pwd)"
            [[ "$(dirname "$output")" == "$runs_root" && "${output##*/}" == hard_patches_comparison_* ]] ||
                { echo "Choose a hard-patches job in $runs_root." >&2; exit 2; }
            [[ -f "$output/candidate/model/latest.pth" ]] ||
                { echo "Checkpoint missing from $output/candidate/model." >&2; exit 1; }
            resume=1
            ;;
        *) echo "Unknown experiment option: $2" >&2; exit 2 ;;
    esac
    if [[ "$resume" == 0 ]]; then
        output="$(mktemp -d "$runs_root/${experiment}_comparison_XXXXXXXX")"
    fi
    nohup setsid --wait bash "$repo/scripts/compare_ldct_loss.sh" "$source_run" --worker "$experiment" "$output" "$resume" \
        </dev/null >>"$output/progress.log" 2>&1 &
    echo "Launcher PID: $!"
    echo "Progress: tail -F '$output/progress.log'"
    echo "Comparison: $output/comparison.txt"
    exit 0
fi

experiment="$3"
output="$4"
candidate="$output/candidate"
resume="${5:-0}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID

exec 9>"$source_run/resume.lock"
flock -n 9 || { echo "Another process holds the baseline lock."; exit 1; }
exec 8>"$runs_root/gpu1_loss_comparison.lock"
flock -n 8 || { echo "Another LDCT comparison is active or waiting for a GPU."; exit 1; }

training_flags=()
if [[ "$resume" == 1 ]]; then
    echo "Resuming the hard-patches job from $candidate/model/latest.pth."
    cmp -s "$source_run/training_manifest.csv" "$candidate/training_manifest.csv" ||
        { echo "Baseline and interrupted job manifests differ." >&2; exit 1; }
    for path in baseline_eval candidate_eval; do
        [[ ! -e "$output/$path" ]] || { echo "Evaluation already started in $output/$path." >&2; exit 1; }
    done
    training_flags+=(--resume)
fi

gpu_max_used_mib="${LDCT_GPU_MAX_USED_MIB:-2048}"
gpu="$("$ldct_python" -I - "$repo/scripts" "${LDCT_GPU_WAIT_MINUTES:-0}" "${LDCT_GPU:-auto}" "$gpu_max_used_mib" <<'PY'
import os
import subprocess
import sys
import time

sys.path.insert(0, sys.argv[1])
from run_ldct_overnight import idle_gpu

try:
    minutes = int(sys.argv[2])
    if minutes < 0:
        raise ValueError
except ValueError:
    raise SystemExit("LDCT_GPU_WAIT_MINUTES must be a nonnegative integer")

selection = sys.argv[3]
try:
    max_used_mib = int(sys.argv[4])
    if max_used_mib <= 0:
        raise ValueError
except ValueError:
    raise SystemExit("LDCT_GPU_MAX_USED_MIB must be a positive integer")
if selection == "auto" and max_used_mib > 2048:
    raise SystemExit("Select a specific GPU when raising the used-memory limit")
devices = subprocess.run(
    ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
    check=True, capture_output=True, text=True, timeout=15,
).stdout.splitlines()
visible = os.environ.get("CUDA_VISIBLE_DEVICES")
allowed = None if visible is None else {part.strip() for part in visible.split(",")}
matched = []
for device in devices:
    identifiers = {part.strip() for part in device.split(",")}
    if selection == "auto" or selection in identifiers:
        matched.append(identifiers)
target = "an available GPU" if selection == "auto" else f"GPU {selection}"
if not matched:
    raise SystemExit(f"{target} is unavailable according to nvidia-smi")
if allowed is not None and not any(identifiers & allowed for identifiers in matched):
    raise SystemExit(f"{target} is excluded by CUDA_VISIBLE_DEVICES in this session")

deadline = time.monotonic() + minutes * 60
while True:
    gpu = idle_gpu(selection, max_used_mib=max_used_mib)
    if gpu is not None:
        print(gpu)
        break
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise SystemExit(
            f"No eligible GPU for {selection!r} after {minutes} minutes "
            f"(requires <{max_used_mib} MiB used and <20% utilization)"
        )
    print(f"Waiting for {target}. {remaining / 60:.1f} minutes left.", file=sys.stderr, flush=True)
    time.sleep(min(60, remaining))
PY
)"
export CUDA_VISIBLE_DEVICES="$gpu"
echo "Selected GPU $gpu (used-memory limit: $gpu_max_used_mib MiB)."

evaluate() {
    "$ldct_python" -I -u "$repo/scripts/evaluate_ldct_run.py" \
        --run-dir "$1" --output "$2" --infer-missing --gpu "$gpu" \
        --gpu-max-used-mib "$gpu_max_used_mib" --patch "${inference_patch[@]}"
}

architecture=small_residual_unet3d
inference_patch=(64 128 128)
hard_patch_fraction=0
if [[ "$experiment" == wide_patch ]]; then
    patch=(64 160 160)
    mse_weight=0
    label="L1 wide patch"
elif [[ "$experiment" == wide_model || "$experiment" == wider_model || "$experiment" == hard_patches ]]; then
    patch=(64 128 128)
    inference_patch=(64 160 160)
    mse_weight=0
    if [[ "$experiment" != wide_model ]]; then
        "$ldct_python" -I - "$source_run/model/config.json" <<'PY'
import json
import sys
from pathlib import Path

config = json.loads(Path(sys.argv[1]).read_text())
if (config.get("architecture") != "wide_residual_unet3d" or config.get("mse_weight") != 0
        or config.get("hard_patch_fraction", 0) != 0):
    raise SystemExit("Use the completed 16-channel L1 candidate as the baseline.")
PY
    fi
    if [[ "$experiment" == wider_model ]]; then
        architecture=wider_residual_unet3d
        label="L1 U-Net 24 channels"
    elif [[ "$experiment" == hard_patches ]]; then
        architecture=wide_residual_unet3d
        label="L1 hard patches"
        hard_patch_fraction=0.5
    else
        architecture=wide_residual_unet3d
        label="L1 U-Net 16 channels"
    fi
else
    patch=(64 128 128)
    mse_weight=0.25
    label="L1 + MSE"
fi

echo "Training $label on GPU $gpu with patch ${patch[*]} (ZYX)."
mkdir -p "$candidate"
if [[ "$resume" == 0 ]]; then
    cp "$source_run/training_manifest.csv" "$candidate/training_manifest.csv"
fi
cache_dir="$source_run/model/volume_cache"
if [[ -f "$source_run/model/config.json" ]]; then
    cache_dir="$("$ldct_python" -I -c 'import json, sys; from pathlib import Path; print(json.loads(Path(sys.argv[1]).read_text()).get("cache_dir") or sys.argv[2])' "$source_run/model/config.json" "$cache_dir")"
fi
trainer=("$ldct_python" -I -u "$repo/scripts/train_ldct_denoising.py")
if [[ "${LDCT_TRACE_SIGTERM:-0}" == 1 ]]; then
    command -v strace >/dev/null || { echo "strace is unavailable for signal tracing." >&2; exit 1; }
    signal_log="$(mktemp "$output/sigterm_XXXXXXXX.log")"
    echo "Signal trace: $signal_log"
    trainer=(strace -f -tt --seccomp-bpf -e trace=none -e signal=SIGTERM -o "$signal_log" "${trainer[@]}")
fi
"${trainer[@]}" \
    --manifest "$candidate/training_manifest.csv" --output "$candidate/model" \
    --epochs 100 --steps 200 --lr 1e-4 --patch "${patch[@]}" --patches-per-pair 8 \
    --cache-dir "$cache_dir" --mse-weight "$mse_weight" --architecture "$architecture" \
    --hard-patch-fraction "$hard_patch_fraction" "${training_flags[@]}"

echo "Evaluating L1 baseline on full validation volumes."
evaluate "$source_run" "$output/baseline_eval"

echo "Evaluating candidate on the same full validation volumes."
evaluate "$candidate" "$output/candidate_eval"

"$ldct_python" -I - "$output" "$label" <<'PY' | tee "$output/comparison.txt"
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
label = sys.argv[2]
baseline, candidate = (
    json.loads((root / name / "evaluation_report.json").read_text())
    for name in ("baseline_eval", "candidate_eval")
)
if baseline["manifest_sha256"] != candidate["manifest_sha256"]:
    raise SystemExit("Validation manifests differ.")
if baseline["protocol"] != candidate["protocol"]:
    raise SystemExit("Evaluation protocols differ.")
if (len(baseline["validation_patient_ids"]) != 8
        or baseline["validation_patient_ids"] != candidate["validation_patient_ids"]
        or any(report["completed_cases"] != 8 for report in (baseline, candidate))):
    raise SystemExit("Expected eight validation patients.")
print(f"Best checkpoint epochs: baseline={baseline['checkpoint_epoch']}, candidate={candidate['checkpoint_epoch']}")
for region in ("all_voxels", "reference_gt_minus950_hu"):
    print(f"\n{region}")
    print(f"{'Metric':<12} {'Input LDCT':>12} {'L1 baseline':>12} {label:>14} {'Delta vs L1':>12}")
    base = baseline["patient_means"][region]
    tuned = candidate["patient_means"][region]
    for metric in ("psnr_db", "mae_hu", "rmse_hu"):
        raw, old, new = (model[metric]["mean"] for model in (base["input"], base["denoised"], tuned["denoised"]))
        print(f"{metric:<12} {raw:12.3f} {old:12.3f} {new:14.3f} {new - old:+12.3f}")
    input_mae = base["input"]["mae_hu"]["mean"]
    baseline_mae = base["denoised"]["mae_hu"]["mean"]
    candidate_mae = tuned["denoised"]["mae_hu"]["mean"]
    if input_mae > 0:
        print(f"MAE reduction: L1 baseline {100 * (1 - baseline_mae / input_mae):.2f}%, "
              f"{label} {100 * (1 - candidate_mae / input_mae):.2f}%")
        if region == "all_voxels":
            target = 0.2 * input_mae
            print(f"80% validation target: MAE <= {target:.3f} HU "
                  f"({'met' if candidate_mae <= target else 'pending'})")

print(f"\n{'Patient':<12} {'L1 MAE (HU)':>13} {'Candidate MAE':>14} {'Delta (HU)':>12}")
for old_case, new_case in zip(baseline["cases"], candidate["cases"], strict=True):
    if (old_case["patient_id"], old_case["low_uid"]) != (new_case["patient_id"], new_case["low_uid"]):
        raise SystemExit("Validation cases differ.")
    old = old_case["metrics"]["all_voxels"]["denoised"]["mae_hu"]
    new = new_case["metrics"]["all_voxels"]["denoised"]["mae_hu"]
    print(f'{old_case["patient_id"]:<12} {old:13.3f} {new:14.3f} {new - old:+12.3f}')
PY
