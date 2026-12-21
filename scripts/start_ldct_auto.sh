#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${LDCT_PYTHON:-$HOME/raid/Clara/envs/ldct-cpython/bin/python}"
runs="$HOME/raid/Clara/ldct_work/overnight_runs"
study="${LDCT_STUDY:-edges}"
case "$study" in
    edges) session="$runs/edge_loss_auto_v1" ;;
    restoration) session="$runs/restoration_auto_v1" ;;
    fit) session="$runs/fit_diagnosis_v1" ;;
    fit-convergence) session="$runs/fit_convergence_v2" ;;
    *) echo "LDCT_STUDY must be edges, restoration, fit, or fit-convergence" >&2; exit 2 ;;
esac
mkdir -p "$session"
baseline="$("$python_bin" -I - "$runs" <<'PY'
import json
from pathlib import Path
import sys
reports = sorted(Path(sys.argv[1]).glob("wide_model_comparison_*/candidate_eval/evaluation_report.json"),
                 key=lambda path: path.stat().st_mtime, reverse=True)
for path in reports:
    report = json.loads(path.read_text())
    if report.get("completed_cases") == 8 and not report.get("failures"):
        print(report["run_dir"])
        break
else:
    raise SystemExit("Completed 16-channel baseline evaluation not found")
PY
)"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
if [[ "${1:-}" == "--clean-gpu1" ]]; then
    exec 8>"$session/queue.lock"
    flock -n 8 || { echo "The optimization queue is already active. Check its status before restarting."; exit 1; }
    "$python_bin" -I - "$repo/scripts" <<'PY'
import os
import sys
sys.path.insert(0, sys.argv[1])
from restart_ldct_on_gpu1 import query_gpu, stop_owned_processes

uuid = query_gpu("uuid", "gpu")[0].strip()
visible = os.environ.get("CUDA_VISIBLE_DEVICES")
if visible is not None and not {"1", uuid}.intersection(part.strip() for part in visible.split(",")):
    raise SystemExit("GPU 1 is outside this session's visible devices")
pids = {int(row.strip()) for row in query_gpu("pid", "compute-apps") if row.strip().isdigit()}
stop_owned_processes(pids)
print("GPU 1 cleanup complete for processes owned by this account.", flush=True)
PY
    flock -u 8
    exec 8>&-
    export LDCT_GPU=1
elif [[ $# != 0 ]]; then
    echo "Usage: bash scripts/start_ldct_auto.sh [--clean-gpu1]" >&2
    exit 2
fi
exec 9>"$runs/gpu1_loss_comparison.lock"
flock -n 9 || { echo "Another LDCT comparison is active. Check its progress before starting the queue."; exit 1; }
if [[ "$study" == fit || "$study" == fit-convergence ]]; then
    diagnostic_flags=()
    if [[ "$study" == fit-convergence ]]; then
        diagnostic_flags+=(--convergence --resume)
    fi
    nohup setsid --wait "$python_bin" -I -u "$repo/scripts/diagnose_ldct_fit.py" \
        --baseline "$baseline" --session "$session" "${diagnostic_flags[@]}" \
        </dev/null >>"$session/progress.log" 2>&1 &
    echo "PID: $!"
    echo "Progress: tail -F '$session/progress.log'"
    echo "Training-only diagnostic: $session/fit_report.json"
    exit 0
fi
nohup setsid --wait "$python_bin" -I -u "$repo/scripts/auto_ldct_optimization.py" \
    --baseline "$baseline" --session "$session" --hours "${LDCT_AUTO_HOURS:-12}" --study "$study" \
    </dev/null >>"$session/progress.log" 2>&1 &
echo "Launcher PID: $!"
echo "Progress: tail -F '$session/progress.log'"
echo "Status: cat '$session/status.json'"
echo "Results: cat '$session/comparison.txt'"
echo "Run this launcher again to resume the same queue."
