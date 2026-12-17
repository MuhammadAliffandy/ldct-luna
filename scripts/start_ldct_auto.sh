#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${LDCT_PYTHON:-$HOME/raid/Clara/envs/ldct-cpython/bin/python}"
runs="$HOME/raid/Clara/ldct_work/overnight_runs"
session="$runs/edge_loss_auto_v1"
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
exec 9>"$runs/gpu1_loss_comparison.lock"
flock -n 9 || { echo "Another LDCT comparison is active. Check its progress before starting the queue."; exit 1; }
nohup setsid --wait "$python_bin" -I -u "$repo/scripts/auto_ldct_optimization.py" \
    --baseline "$baseline" --session "$session" --hours "${LDCT_AUTO_HOURS:-12}" \
    </dev/null >>"$session/progress.log" 2>&1 &
echo "Launcher PID: $!"
echo "Progress: tail -F '$session/progress.log'"
echo "Status: cat '$session/status.json'"
echo "Results: cat '$session/comparison.txt'"
echo "Run this launcher again to resume the same queue."
