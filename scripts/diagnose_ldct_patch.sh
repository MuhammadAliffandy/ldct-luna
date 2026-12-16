#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${LDCT_PYTHON:-$HOME/raid/Clara/envs/ldct-cpython/bin/python}"
comparison="$(cd "${1:?Usage: bash scripts/diagnose_ldct_patch.sh WIDE_PATCH_COMPARISON_DIR}" && pwd)"
[[ -x "$python_bin" ]]

if [[ $# == 1 ]]; then
    job="$(mktemp -d "$comparison/patch_diagnosis_XXXXXXXX")"
    nohup setsid --wait bash "$repo/scripts/diagnose_ldct_patch.sh" "$comparison" "$job" \
        </dev/null >"$job/progress.log" 2>&1 &
    echo "Progress: tail -F '$job/progress.log'"
    echo "Comparison: $job/comparison.txt"
    exit 0
fi

job="$2"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
exec 9>"$(dirname "$comparison")/gpu1_loss_comparison.lock"
flock -n 9 || { echo "Another LDCT comparison is active on GPU 1." >&2; exit 1; }

for model in baseline candidate; do
    prior="$comparison/${model}_eval/evaluation_report.json"
    run="$("$python_bin" -I -c 'import json, sys; from pathlib import Path; print(json.loads(Path(sys.argv[1]).read_text())["run_dir"])' "$prior")"
    "$python_bin" -I -u "$repo/scripts/evaluate_ldct_run.py" \
        --run-dir "$run" --output "$job/$model" --infer-missing --gpu 1 --patch 64 160 160
done

"$python_bin" -I - "$comparison" "$job" <<'PY' | tee "$job/comparison.txt"
import json
import sys
from pathlib import Path

previous_root, job = map(Path, sys.argv[1:])
print(f"{'Model':<12} {'Inference patch':<18} {'PSNR (dB)':>10} {'MAE (HU)':>10} {'MAE reduction':>14}")
for model in ("baseline", "candidate"):
    previous = json.loads((previous_root / f"{model}_eval/evaluation_report.json").read_text())
    current = json.loads((job / model / "evaluation_report.json").read_text())
    for key in ("checkpoint_sha256", "manifest_sha256", "validation_patient_ids"):
        if previous[key] != current[key]:
            raise SystemExit(f"{model}: {key} changed between evaluations")
    for patch, report in (("64 x 128 x 128", previous), ("64 x 160 x 160", current)):
        if report["completed_cases"] != 8 or report["failures"] or report.get("test_patient_ids"):
            raise SystemExit("Expected eight completed validation cases")
        metrics = report["patient_means"]["all_voxels"]
        mae = metrics["denoised"]["mae_hu"]["mean"]
        psnr = metrics["denoised"]["psnr_db"]["mean"]
        reduction = 100 * (1 - mae / metrics["input"]["mae_hu"]["mean"])
        print(f"{model:<12} {patch:<18} {psnr:10.3f} {mae:10.3f} {reduction:13.2f}%")
PY
