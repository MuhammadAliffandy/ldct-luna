#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ldct_python="${LDCT_PYTHON:-$HOME/raid/Clara/envs/ldct-cpython/bin/python}"
ldct_local="${LDCT_LOCAL_ROOT:-$HOME/raid/Clara/ldct_local}"
ldct_work="${LDCT_WORK_ROOT:-$HOME/raid/Clara/ldct_work}"
"$ldct_python" -I -c 'import platform; assert platform.python_implementation() == "CPython"'
command -v rclone >/dev/null
if [[ -f "$ldct_work/inventory.json" ]]; then
    "$ldct_python" -I -u "$repo_root/scripts/prepare_ldct_pairs.py" --work-dir "$ldct_work" --archive-reviews-only
fi
"$ldct_python" -I -u "$repo_root/scripts/stage_ldct_counterparts.py" --local-root "$ldct_local" --copy
"$ldct_python" -I -u "$repo_root/scripts/dgx_ldct.py" inventory --root "$ldct_local" --output "$ldct_work"
"$ldct_python" -I -u "$repo_root/scripts/dgx_ldct.py" convert --output "$ldct_work" --dose all --limit 0
"$ldct_python" -I -u "$repo_root/scripts/prepare_ldct_pairs.py" --work-dir "$ldct_work"
