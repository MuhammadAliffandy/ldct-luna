#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ldct_env_prefix="${LDCT_ENV_PREFIX:-$HOME/raid/Clara/envs/ldct-cpython}"
ldct_runtime_root="${LDCT_RUNTIME_ROOT:-$HOME/raid/Clara/ldct_runtime}"
conda_executable="${CONDA_EXE:-$(command -v conda || true)}"
if [[ -z "$conda_executable" || ! -x "$conda_executable" ]]; then
    echo "Cannot find the conda executable. Run from a Conda-initialized terminal." >&2
    exit 1
fi
mkdir -p "$ldct_runtime_root/tmp" "$ldct_runtime_root/conda_pkgs"
export TMPDIR="$ldct_runtime_root/tmp"
if [[ ! -x "$ldct_env_prefix/bin/python" ]]; then
    CONDA_PKGS_DIRS="$ldct_runtime_root/conda_pkgs" "$conda_executable" create \
        --prefix "$ldct_env_prefix" --override-channels --channel conda-forge \
        'python=3.10.*=*_cpython' pip -y
fi
env -u PYTHONPATH -u PYTHONHOME "$ldct_env_prefix/bin/python" -I -c \
    'import platform, sys; print(sys.executable, platform.python_implementation(), sys.version); assert platform.python_implementation() == "CPython", "Existing target environment is not CPython; choose a new LDCT_ENV_PREFIX"'
env -u PYTHONPATH -u PYTHONHOME "$ldct_env_prefix/bin/python" -I -c \
    'from pathlib import Path; import sys; path = Path(sys.prefix) / "conda-meta/pinned"; text = path.read_text() if path.exists() else ""; pin = "python=3.10.*=*_cpython"; path.write_text(text.rstrip() + "\n" + pin + "\n") if pin not in text.splitlines() else None'
env -u PYTHONPATH -u PYTHONHOME "$ldct_env_prefix/bin/python" -I -m pip install \
    --no-cache-dir --only-binary=:all: --requirement "$repo_root/requirements-dgx-preprocess.txt"
env -u PYTHONPATH -u PYTHONHOME "$ldct_env_prefix/bin/python" -I -c \
    'from PIL import Image, features; import pydicom, SimpleITK, numpy; print("DICOM imports OK", "pydicom=" + pydicom.__version__, "numpy=" + numpy.__version__)'
echo "Ready. Activate with: conda activate \"$ldct_env_prefix\""
echo "For an alias-independent interpreter, use: \"$ldct_env_prefix/bin/python\" -I"
