#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CORE_DIR="${REPO_ROOT}/Ashen Core"
OUT_DIR_RAW="${1:-${REPO_ROOT}/dist}"
mkdir -p -- "${OUT_DIR_RAW}"
OUT_DIR="$(cd -- "${OUT_DIR_RAW}" && pwd)"

case "${OUT_DIR}" in
    ""|"/"|"${HOME:-__unset__}"|"${REPO_ROOT}"|"${CORE_DIR}")
        echo "ERROR: Refusing unsafe OUT_DIR: ${OUT_DIR}" >&2
        exit 1
        ;;
esac

TMP_SMOKE=""
cleanup() {
    if [ -n "${TMP_SMOKE}" ] && [ -d "${TMP_SMOKE}" ]; then
        rm -rf -- "${TMP_SMOKE}"
    fi
    rm -rf -- "${CORE_DIR}/build" "${CORE_DIR}/src/ashen_core.egg-info"
}
trap cleanup EXIT

echo "==> [1/7] Checking credential and denylist hygiene across tracked files..."
SECRET_REGEX='ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----'
if git -C "${REPO_ROOT}" grep -n -E "${SECRET_REGEX}" -- ':!scripts/verify_release.sh'; then
    echo "ERROR: Potential secret token found in tracked files!" >&2
    exit 1
fi
if [ -n "${ASHEN_DENYLIST_FILE:-}" ] && [ -f "${ASHEN_DENYLIST_FILE}" ]; then
    if git -C "${REPO_ROOT}" grep -n -i -F -f "${ASHEN_DENYLIST_FILE}"; then
        echo "ERROR: Restricted identifier found in tracked files!" >&2
        exit 1
    fi
fi
echo "    Repository hygiene check passed."

echo "==> [2/7] Verifying SOURCE.sha256 manifest & first_shot.py integrity..."
rm -rf -- "${CORE_DIR}/build" "${CORE_DIR}/src/ashen_core.egg-info"
python3 "${CORE_DIR}/first_shot.py" --verify-only
python3 "${CORE_DIR}/test_first_shot.py" -v

DEFAULT_GL_BACKEND="egl"
if [ "$(uname -s)" = "Darwin" ]; then
    DEFAULT_GL_BACKEND="cgl"
fi
export ASHEN_GL_BACKEND="${ASHEN_GL_BACKEND:-${DEFAULT_GL_BACKEND}}"

echo "==> [3/7] Running ordered-pass test suite (test_ordered.py) [backend=${ASHEN_GL_BACKEND}]..."
PYTHONPATH="${CORE_DIR}/src" python3 "${CORE_DIR}/test_ordered.py" -v

echo "==> [4/7] Running Ashen Core unit, EGL, MP4, PBR & 3D loader test suite..."
PYTHONPATH="${CORE_DIR}/src" python3 -m unittest discover -s "${CORE_DIR}/tests" -v

echo "==> [5/7] Running CLI --version & ashen doctor..."
PYTHONPATH="${CORE_DIR}/src" python3 -m ashen_core --version
PYTHONPATH="${CORE_DIR}/src" python3 -m ashen_core doctor

echo "==> [6/7] Smoke-testing examples/pbr_studio_demo.py (--still & --flight) and examples/nvenc_8k_stream.py..."
TMP_SMOKE="$(mktemp -d)"
PYTHONPATH="${CORE_DIR}/src" \
    python3 "${REPO_ROOT}/examples/pbr_studio_demo.py" \
    --out "${TMP_SMOKE}/pbr" --still --flight --seconds 0.25 --fps 8 --width 320 --height 180 --samples 1 --shadow-size 256
PYTHONPATH="${CORE_DIR}/src" \
    python3 "${REPO_ROOT}/examples/pbr_studio_demo.py" \
    --out "${TMP_SMOKE}/pbr_stream" --flight --stream --codec prores --seconds 0.25 --fps 8 --width 320 --height 180 --samples 1 --shadow-size 256
PYTHONPATH="${CORE_DIR}/src" \
    python3 "${REPO_ROOT}/examples/glb_prores_studio.py" \
    --out "${TMP_SMOKE}/glb_prores" --codec prores --seconds 0.25 --fps 8 --subframes 2 --width 320 --height 180 --samples 1 --shadow-size 256 --still
PYTHONPATH="${CORE_DIR}/src" \
    python3 "${REPO_ROOT}/examples/hdr_clearcoat_4k_prores.py" \
    --out "${TMP_SMOKE}/hdr_4k_smoke" --width 320 --height 180 --fps 8 --seconds 0.25 --samples 1 --shadow-size 256
PYTHONPATH="${CORE_DIR}/src" \
    python3 "${REPO_ROOT}/examples/velvet_volume_iridescence_4k_prores.py" \
    --out "${TMP_SMOKE}/v026_4k_smoke" --width 320 --height 180 --fps 8 --seconds 0.25 --samples 1 --shadow-size 256
PYTHONPATH="${CORE_DIR}/src" \
    python3 "${REPO_ROOT}/examples/anisotropy_dispersion_4k_prores.py" \
    --out "${TMP_SMOKE}/v027_4k_smoke" --width 320 --height 180 --fps 8 --seconds 0.25 --samples 1 --shadow-size 256
PYTHONPATH="${CORE_DIR}/src" \
    python3 "${REPO_ROOT}/examples/diffuse_transmission_4k_prores.py" \
    --out "${TMP_SMOKE}/v028_4k_smoke" --width 320 --height 180 --fps 8 --seconds 0.25 --samples 1 --shadow-size 256
PYTHONPATH="${CORE_DIR}/src" \
    python3 "${REPO_ROOT}/examples/emissive_strength_hdr_bloom_4k_prores.py" \
    --out "${TMP_SMOKE}/v029_4k_smoke" --width 320 --height 180 --fps 8 --seconds 0.25 --samples 1 --shadow-size 256
PYTHONPATH="${CORE_DIR}/src" \
    python3 "${REPO_ROOT}/examples/nvenc_8k_stream.py" \
    --width 320 --height 180 --duration 0.5 --fps 8 --codec libx264 --keyframe "${TMP_SMOKE}/key.png"
PYTHONPATH="${CORE_DIR}/src" \
    python3 "${REPO_ROOT}/examples/nvenc_8k_stream.py" \
    --width 320 --height 180 --duration 0.5 --fps 8 --codec libx264 --out "${TMP_SMOKE}/stream.mp4"

echo "==> [7/7] Building release artifacts (Ashen-Core-X-0.2.9.zip, wheel, sdist & SHA256SUMS.txt)..."
rm -rf -- "${OUT_DIR}" "${CORE_DIR}/build" "${CORE_DIR}/src/ashen_core.egg-info"
mkdir -p -- "${OUT_DIR}"

python3 -c '
from pathlib import Path
import subprocess, sys, tempfile, zipfile

core_dir = Path(sys.argv[1])
zip_out = Path(sys.argv[2])
manifest_names = [
    line.split("  ", 1)[1]
    for line in (core_dir / "SOURCE.sha256").read_text(encoding="ascii").splitlines()
    if line.strip()
]
all_names = sorted(set(manifest_names) | {"SOURCE.sha256", "first_shot.py"})
with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for rel in all_names:
        info = zipfile.ZipInfo(f"Ashen Core/{rel}", date_time=(2026, 12, 24, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o644 << 16
        zf.writestr(info, (core_dir / rel).read_bytes())

with tempfile.TemporaryDirectory() as check_dir:
    with zipfile.ZipFile(zip_out, "r") as zf:
        zf.extractall(check_dir)
    subprocess.run([sys.executable, str(Path(check_dir) / "Ashen Core" / "first_shot.py"), "--verify-only"], check=True)
print(f"    Packaged & verified {len(all_names)} Core files -> {zip_out.name}")
' "${CORE_DIR}" "${OUT_DIR}/Ashen-Core-X-0.2.9.zip"

if python3 -m pip --version >/dev/null 2>&1; then
    BUILD_ISO_FLAG="--no-build-isolation"
    if ! python3 -c "import setuptools, packaging.licenses" >/dev/null 2>&1; then
        BUILD_ISO_FLAG=""
    fi
    python3 -m pip wheel --no-deps ${BUILD_ISO_FLAG} -w "${OUT_DIR}" "${CORE_DIR}"
else
    (cd "${CORE_DIR}" && python3 -c 'import setuptools.build_meta as bm, sys; bm.build_wheel(sys.argv[1])' "${OUT_DIR}")
fi
(cd "${CORE_DIR}" && python3 -c 'import setuptools.build_meta as bm, sys; bm.build_sdist(sys.argv[1])' "${OUT_DIR}")
rm -rf -- "${CORE_DIR}/build" "${CORE_DIR}/src/ashen_core.egg-info"

python3 -c '
from pathlib import Path
import subprocess, sys, tarfile, tempfile

out_dir = Path(sys.argv[1])
sdists = sorted(out_dir.glob("ashen_core-*.tar.gz"))
assert sdists, "No sdist built"
with tempfile.TemporaryDirectory() as check_dir:
    root_resolved = Path(check_dir).resolve()
    with tarfile.open(sdists[-1], "r:gz") as tf:
        if hasattr(tarfile, "data_filter"):
            tf.extractall(check_dir, filter="data")
        else:
            for member in tf.getmembers():
                target = (root_resolved / member.name).resolve()
                if member.issym() or member.islnk() or not target.is_relative_to(root_resolved):
                    raise ValueError(f"Unsafe tar member: {member.name}")
            tf.extractall(check_dir)
    extracted = next(Path(check_dir).glob("ashen_core-*"))
    for meta in ("PKG-INFO", "setup.cfg"):
        (extracted / meta).unlink(missing_ok=True)
    subprocess.run([sys.executable, str(extracted / "first_shot.py"), "--verify-only"], check=True)
print(f"    Extracted & verified sdist -> {sdists[-1].name}")
' "${OUT_DIR}"

python3 -c '
import hashlib, sys
from pathlib import Path
out = Path(sys.argv[1])
files = [out / "Ashen-Core-X-0.2.9.zip", *sorted(out.glob("*.whl")), *sorted(out.glob("*.tar.gz"))]
lines = []
for f in files:
    d = hashlib.sha256(f.read_bytes()).hexdigest()
    lines.append(f"{d}  {f.name}")
    print(f"{f.name}: OK")
(out / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
' "${OUT_DIR}"
echo "==> Release verification & artifact build PASSED!"
