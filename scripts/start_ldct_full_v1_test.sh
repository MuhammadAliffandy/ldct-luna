#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ldct_python="${LDCT_PYTHON:-$HOME/raid/Clara/envs/ldct-cpython/bin/python}"
baseline="${1:-$HOME/raid/Clara/ldct_work/overnight_runs/20261215_141944_1188039}"
split_dir="${LDCT_FULL_DATA_ROOT:-$HOME/raid/Clara/ldct_full_dataset_v1}/04_MANIFESTS/draft_split_v2"
test_manifest="${2:-}"

[[ -x "$ldct_python" && -f "$baseline/model/best.pth" ]] ||
    { echo "Missing Python environment or baseline best.pth." >&2; exit 1; }
if [[ -z "$test_manifest" ]]; then
    shopt -s nullglob nocaseglob
    candidates=()
    for file in "$split_dir"/*test*.csv; do
        if [[ "${file##*/}" != *train* && "${file##*/}" != *val* ]]; then
            candidates+=("$file")
        fi
    done
    if (( ${#candidates[@]} != 1 )); then
        echo "Expected one test CSV in $split_dir. Pass the test CSV as the second argument." >&2
        exit 1
    fi
    test_manifest="${candidates[0]}"
fi
[[ -f "$test_manifest" ]] || { echo "Missing test CSV: $test_manifest" >&2; exit 1; }

job="$(mktemp -d "$baseline/held_out_test_XXXXXXXX")"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
nohup setsid --wait "$ldct_python" -I -u "$repo/scripts/evaluate_ldct_run.py" \
    --run-dir "$baseline" --test-manifest "$test_manifest" --expected-epoch 99 \
    --output "$job/results" --infer-missing --gpu 1 \
    </dev/null >"$job/progress.log" 2>&1 &
echo "Launcher PID: $!"
echo "Progress: tail -F '$job/progress.log'"
echo "Report: $job/results/evaluation_report.json"
