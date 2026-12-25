#!/usr/bin/env bash
set -euo pipefail

# One-command Linux / Google Colab GPU / Headless Cloud/Workstation VMs setup for Ashen Engine Core.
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

# On Google Colab / GPU containers, libEGL_nvidia.so.0 is often mounted (e.g. /usr/lib64-nvidia)
# without /usr/share/glvnd/egl_vendor.d/10_nvidia.json, causing libglvnd to fall back to Mesa llvmpipe.
if command -v nvidia-smi >/dev/null 2>&1 && [ ! -f /usr/share/glvnd/egl_vendor.d/10_nvidia.json ] && [ -w /usr/share/glvnd/egl_vendor.d -o "$(id -u)" -eq 0 ]; then
    NVIDIA_EGL="$(ldconfig -p 2>/dev/null | awk -F'=> ' '/libEGL_nvidia\.so\.0/{print $2; exit}' || true)"
    if [ -z "${NVIDIA_EGL}" ]; then
        for cand in /usr/lib64-nvidia/libEGL_nvidia.so.0 /usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0 /usr/local/nvidia/lib64/libEGL_nvidia.so.0; do
            if [ -f "${cand}" ]; then
                NVIDIA_EGL="${cand}"
                break
            fi
        done
    fi
    if [ -n "${NVIDIA_EGL}" ]; then
        NVIDIA_EGL_REAL="$(realpath -e -- "${NVIDIA_EGL}" 2>/dev/null || true)"
        if [ -z "${NVIDIA_EGL_REAL}" ] || [ ! -f "${NVIDIA_EGL_REAL}" ]; then
            echo "WARNING: Ignoring non-existent NVIDIA EGL path: ${NVIDIA_EGL}" >&2
        elif [ -n "$(find "${NVIDIA_EGL_REAL}" -maxdepth 0 \( ! -user root -o -perm /022 \) 2>/dev/null)" ]; then
            echo "WARNING: Refusing untrusted NVIDIA EGL library (must be root-owned and not group/world-writable): ${NVIDIA_EGL_REAL}" >&2
        else
            echo "==> Registering NVIDIA EGL ICD (/usr/share/glvnd/egl_vendor.d/10_nvidia.json -> ${NVIDIA_EGL_REAL})..."
            SUDO=""
            if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then
                SUDO="sudo"
            fi
            ${SUDO} mkdir -p /usr/share/glvnd/egl_vendor.d
            ICD_JSON="$(python3 -c 'import json, sys; print(json.dumps({"file_format_version": "1.0.0", "ICD": {"library_path": sys.argv[1]}}, indent=2))' "${NVIDIA_EGL_REAL}")"
            TMP_ICD="$(${SUDO} mktemp /usr/share/glvnd/egl_vendor.d/.10_nvidia.json.XXXXXX)"
            printf '%s\n' "${ICD_JSON}" | ${SUDO} tee "${TMP_ICD}" >/dev/null
            ${SUDO} chmod 0644 "${TMP_ICD}"
            ${SUDO} mv -f "${TMP_ICD}" /usr/share/glvnd/egl_vendor.d/10_nvidia.json
        fi
    fi
fi

echo "==> Installing ashen-core in editable mode..."
PIP_FLAGS=()
if [ -z "${VIRTUAL_ENV:-}" ] && [ -z "${CONDA_PREFIX:-}" ] && [ "$(id -u)" -ne 0 ]; then
    PIP_FLAGS+=(--user)
fi
python3 -m pip install --quiet ${PIP_FLAGS[@]+"${PIP_FLAGS[@]}"} -e "${CORE_DIR}"

echo "==> Running ashen doctor..."
python3 -m ashen_core doctor

echo "==> Running unit test suite..."
python3 -m unittest discover -s "${CORE_DIR}/tests" -v
python3 "${CORE_DIR}/test_ordered.py"
python3 "${CORE_DIR}/test_first_shot.py"

echo "==> Ashen Engine Linux setup complete!"
