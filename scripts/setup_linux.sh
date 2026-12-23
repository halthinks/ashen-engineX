#!/usr/bin/env bash
set -euo pipefail

# One-command Linux / Google Colab GPU / InstaBox setup for Ashen Engine Core.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CORE_DIR="${REPO_ROOT}/Ashen Core"

echo "==> Ashen Engine Linux Setup"
echo "    Repo: ${REPO_ROOT}"
echo "    Python: $(python3 --version)"

if command -v nvidia-smi >/dev/null 2>&1; then
    echo "    GPU detected:"
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
else
    echo "    No NVIDIA GPU detected; will use Mesa EGL / software OpenGL if available."
fi

# Install headless EGL/OpenGL runtime libraries on Debian/Ubuntu if missing and apt-get is available.
if command -v apt-get >/dev/null 2>&1; then
    NEED_APT=0
    for lib in libEGL.so.1 libGL.so.1; do
        if ! ldconfig -p 2>/dev/null | grep -q "${lib}"; then
            NEED_APT=1
        fi
    done
    if [ "${NEED_APT}" -eq 1 ]; then
        echo "==> Installing headless EGL/OpenGL runtime libraries via apt-get..."
        SUDO=""
        if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then
            SUDO="sudo"
        fi
        DEBIAN_FRONTEND=noninteractive ${SUDO} apt-get update -qq
        DEBIAN_FRONTEND=noninteractive ${SUDO} apt-get install -y -qq libegl1 libgl1 libgles2 libgl1-mesa-dri ffmpeg
    fi
fi

echo "==> Installing ashen-core in editable mode..."
PIP_FLAGS=()
if [ -z "${VIRTUAL_ENV:-}" ] && [ -z "${CONDA_PREFIX:-}" ] && [ "$(id -u)" -ne 0 ]; then
    PIP_FLAGS+=(--user)
fi
python3 -m pip install --quiet "${PIP_FLAGS[@]}" -e "${CORE_DIR}"

echo "==> Running ashen doctor..."
python3 -m ashen_core doctor

echo "==> Running unit test suite..."
python3 -m unittest discover -s "${CORE_DIR}/tests" -v
python3 "${CORE_DIR}/test_ordered.py"
python3 "${CORE_DIR}/test_first_shot.py"

echo "==> Ashen Engine Linux setup complete!"
