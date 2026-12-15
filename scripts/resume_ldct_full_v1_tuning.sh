#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ldct_python="${LDCT_PYTHON:-$HOME/raid/Clara/envs/ldct-cpython/bin/python}"
run_dir="${1:-}"
mode="${2:-launch}"

if [[ "$mode" == "--worker" ]]; then
    run_dir="$(cd "$run_dir" && pwd)"
else
    [[ -n "$run_dir" ]] || { echo "Usage: bash $0 RUN_DIR" >&2; exit 2; }
    run_dir="$(cd "$run_dir" && pwd)"
fi

manifest="$run_dir/training_manifest.csv"
model_dir="$run_dir/model"
checkpoint="$model_dir/latest.pth"
status_file="$run_dir/resume_status.json"
log_file="$run_dir/training_resume.log"
pid_file="$run_dir/resume.pid"
gpu="${LDCT_GPU:-1}"
hours="${LDCT_TUNING_HOURS:-6}"

[[ -x "$ldct_python" ]] || { echo "CPython environment not found: $ldct_python" >&2; exit 1; }
[[ -f "$manifest" ]] || { echo "Run manifest not found: $manifest" >&2; exit 1; }
[[ -f "$checkpoint" ]] || { echo "Latest checkpoint not found: $checkpoint" >&2; exit 1; }
command -v nvidia-smi >/dev/null || { echo "Cannot find nvidia-smi." >&2; exit 1; }
command -v flock >/dev/null || { echo "Cannot find flock; duplicate-run protection is unavailable." >&2; exit 1; }

if [[ "$mode" != "--worker" ]]; then
    if [[ -f "$pid_file" ]] && kill -0 "$(cat "$pid_file")" 2>/dev/null; then
        echo "A resume process may already be running (PID $(cat "$pid_file")). Check $status_file" >&2
        exit 1
    fi
    nohup setsid bash "$0" "$run_dir" --worker > "$run_dir/resume_supervisor.log" 2>&1 < /dev/null &
    worker_pid=$!
    printf '%s\n' "$worker_pid" > "$pid_file"
    sleep 2
    if ! kill -0 "$worker_pid" 2>/dev/null; then
        cat "$run_dir/resume_supervisor.log" >&2
        exit 1
    fi
    echo "Resuming from checkpoint under nohup/setsid. PID=$worker_pid GPU=$gpu"
    echo "Run: $run_dir"
    echo "Progress: tail -F '$log_file'"
    echo "Status: cat '$status_file'"
    exit 0
fi

exec 9>"$run_dir/resume.lock"
flock -n 9 || { echo "A resume worker already holds $run_dir/resume.lock" >&2; exit 1; }

gpu="$($ldct_python -I - "$gpu" <<'PY'
import subprocess
import sys

requested = sys.argv[1]
raw = subprocess.run(
    ["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
    check=True, capture_output=True, text=True, timeout=15,
).stdout
devices = []
for line in raw.splitlines():
    index, uuid, memory, utilization = (value.strip() for value in line.split(","))
    devices.append((index, uuid, float(memory), float(utilization)))
matches = [item for item in devices if requested in {item[0], item[1]}]
if len(matches) != 1:
    raise SystemExit(f"GPU {requested} was not found; visible GPUs: {[d[0] for d in devices]}")
index, uuid, memory, utilization = matches[0]
if memory >= 2048 or utilization >= 20:
    raise SystemExit(f"GPU {index} is busy (memory={memory:.0f} MiB, utilization={utilization:.0f}%). No job launched.")
print(index)
PY
)"

"$ldct_python" -I - "$repo_root" "$manifest" "$checkpoint" <<'PY'
import hashlib
import json
import platform
import sys
from pathlib import Path

import torch

repo_root, manifest_text, checkpoint_text = sys.argv[1:]
sys.path.insert(0, str(Path(repo_root) / "scripts"))
from train_ldct_denoising import read_pairs

manifest, checkpoint = Path(manifest_text), Path(checkpoint_text)
if platform.python_implementation() != "CPython":
    raise SystemExit("Expected CPython environment")
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("CUDA BF16 is unavailable")
train, val = read_pairs(manifest, smoke=False)
fingerprint = hashlib.sha256(json.dumps(
    sorted(train + val, key=lambda row: (row.get("low_uid", ""), row["low_image"])),
    sort_keys=True,
).encode()).hexdigest()
state = torch.load(checkpoint, map_location="cpu", weights_only=False)
if state.get("manifest_fingerprint") != fingerprint:
    raise SystemExit("Checkpoint and manifest do not match; refusing resume")
print(f"Resume preflight passed: {len(train)} train pairs, {len(val)} validation pairs")
print(f"Checkpoint epoch={state['epoch']}, completed={state['epoch_complete']}, steps={state['steps_completed_in_epoch']}")
PY

stop_at="$($ldct_python -I -c 'import sys,time; print(time.time()+float(sys.argv[1])*3600)' "$hours")"
started_at="$(date -Iseconds)"

write_status() {
    LDCT_RESUME_STATUS="$status_file" LDCT_RESUME_STATE="$1" LDCT_RESUME_PID="$$" \
    LDCT_RESUME_GPU="$gpu" LDCT_RESUME_STARTED="$started_at" LDCT_RESUME_STOP_AT="$stop_at" \
    LDCT_RESUME_EXIT="${2:-}" LDCT_RESUME_LOG="$log_file" \
    "$ldct_python" -I - <<'PY'
import json
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

path = Path(os.environ["LDCT_RESUME_STATUS"])
data = {
    "state": os.environ["LDCT_RESUME_STATE"],
    "pid": int(os.environ["LDCT_RESUME_PID"]),
    "gpu": os.environ["LDCT_RESUME_GPU"],
    "started_at": os.environ["LDCT_RESUME_STARTED"],
    "stop_at": datetime.fromtimestamp(float(os.environ["LDCT_RESUME_STOP_AT"]), ZoneInfo("Asia/Jakarta")).isoformat(),
    "updated_at": datetime.now(ZoneInfo("Asia/Jakarta")).isoformat(),
    "log": os.environ["LDCT_RESUME_LOG"],
}
if os.environ.get("LDCT_RESUME_EXIT"):
    data["returncode"] = int(os.environ["LDCT_RESUME_EXIT"])
temporary = path.with_suffix(".partial.json")
temporary.write_text(json.dumps(data, indent=2))
temporary.replace(path)
PY
}

write_status running
set +e
CUDA_VISIBLE_DEVICES="$gpu" "$ldct_python" -I -u "$repo_root/scripts/train_ldct_denoising.py" \
    --manifest "$manifest" --output "$model_dir" --epochs "${LDCT_EPOCHS:-100}" \
    --steps "${LDCT_STEPS_PER_EPOCH:-200}" --lr "${LDCT_LR:-1e-4}" \
    --patch "${LDCT_PATCH_Z:-64}" "${LDCT_PATCH_Y:-128}" "${LDCT_PATCH_X:-128}" \
    --patches-per-pair "${LDCT_PATCHES_PER_PAIR:-8}" --stop-at "$stop_at" --resume \
    >> "$log_file" 2>&1
exit_code=$?
set -e
if (( exit_code == 0 )); then
    write_status finished "$exit_code"
else
    write_status interrupted "$exit_code"
fi
exit "$exit_code"
