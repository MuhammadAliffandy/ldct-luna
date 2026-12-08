#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ldct_python="${LDCT_PYTHON:-$HOME/raid/Clara/envs/ldct-cpython/bin/python}"
ldct_work="${LDCT_WORK_ROOT:-$HOME/raid/Clara/ldct_work}"
mkdir -p "$ldct_work/overnight_runs" "$HOME/raid/Clara/ldct_runtime/tmp"
export TMPDIR="$HOME/raid/Clara/ldct_runtime/tmp"
arguments=("$@")
needs_rclone=1
for ((index=0; index<${#arguments[@]}; index++)); do
    if [[ "${arguments[$index]}" == "--existing-manifest" ]]; then
        next=$((index+1))
        arguments[$next]="$("$ldct_python" -I -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).expanduser().resolve(strict=True))' "${arguments[$next]}")"
        needs_rclone=0
    elif [[ "${arguments[$index]}" == --existing-manifest=* ]]; then
        existing="${arguments[$index]#--existing-manifest=}"
        resolved="$("$ldct_python" -I -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).expanduser().resolve(strict=True))' "$existing")"
        arguments[$index]="--existing-manifest=$resolved"
        needs_rclone=0
    elif [[ "${arguments[$index]}" == "--source" ]]; then
        next=$((index+1))
        if [[ "${arguments[$next]}" == /* || "${arguments[$next]}" == '~/'* || "${arguments[$next]}" == ./* || "${arguments[$next]}" == ../* ]]; then
            needs_rclone=0
        fi
    elif [[ "${arguments[$index]}" == --source=/* || "${arguments[$index]}" == '--source=~/'* || "${arguments[$index]}" == --source=./* || "${arguments[$index]}" == --source=../* ]]; then
        needs_rclone=0
    fi
done
"$ldct_python" -I -c 'import platform, torch, SimpleITK, numpy; from PIL import Image; assert platform.python_implementation() == "CPython"; assert torch.cuda.is_available(); assert torch.cuda.is_bf16_supported(); print("Preflight: CPython and CUDA BF16 ready")'
if [[ "$needs_rclone" == 1 ]] && ! command -v rclone >/dev/null; then
    for executable in "$HOME/miniconda3/envs/ldct-sammed3d/bin/rclone" /usr/local/bin/rclone /usr/bin/rclone; do
        if [[ -x "$executable" ]]; then
            export PATH="$(dirname "$executable"):$PATH"
            break
        fi
    done
fi
if [[ "$needs_rclone" == 1 ]]; then
    command -v rclone >/dev/null || { echo "Cannot find rclone. Its old ldct-sammed3d environment must remain available." >&2; exit 1; }
fi
command -v nvidia-smi >/dev/null || { echo "Cannot find nvidia-smi." >&2; exit 1; }
run_dir="$ldct_work/overnight_runs/$(TZ=Asia/Jakarta date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$run_dir"
nohup "$ldct_python" -I -u "$repo_root/scripts/run_ldct_overnight.py" \
    --run-dir "$run_dir" --work-dir "$ldct_work" "${arguments[@]}" > "$run_dir/runner.log" 2>&1 < /dev/null &
runner_pid=$!
sleep 2
if ! kill -0 "$runner_pid" 2>/dev/null; then
    cat "$run_dir/runner.log"
    exit 1
fi
ln -sfn "$run_dir" "$ldct_work/overnight_latest"
printf 'Runner launched, PID=%s\nRun directory: %s\n' "$runner_pid" "$run_dir"
printf 'Status: cat "%s/overnight_latest/status.json"\n' "$ldct_work"
printf 'Training log: tail -F "%s/overnight_latest/training.log"\n' "$ldct_work"
printf 'You may close this SSH terminal. Morning report: %s/overnight_latest/morning_report.json\n' "$ldct_work"
