# Modified in 2026 by halthinks (ashen-engineX 0.2.0) from Ashen Core 0.1.0rc6:
# added 64-bit Linux CPython 3.10+ support, POSIX venv paths, and re-stamped SOURCE.sha256 manifest.
"""Verify Ashen, build a local environment and make your first Meridian take."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import runpy
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
EXPECTED = "a6388f8a023a08a36e8d8696e4ebd24cd84516901cd82e283a147f93bab86c01"


def _is_reparse_point(path):
    return bool(getattr(path.lstat(), "st_file_attributes", 0) & 1024)


def verify(root=ROOT):
    raw = (root / "SOURCE.sha256").read_bytes()
    if sha256(raw).hexdigest() != EXPECTED:
        raise ValueError("Unexpected source manifest. Obtain a clean trusted checkout.")
    items = {}
    for line in raw.decode("ascii").splitlines():
        digest, name = line.split("  ", 1)
        path = root / name
        if not path.is_file():
            raise ValueError("Missing source file: " + name + ". Get a fresh trusted copy.")
        if path.resolve() != path or not path.is_relative_to(root) or name in items:
            raise ValueError("Unexpected source path")
        data = path.read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError("Changed source file: " + name + ". Get a fresh trusted copy.")
        items[name] = data
    if root == ROOT:
        allowed = set(items) | {"SOURCE.sha256", "first_shot.py"}
        actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts and not any(part.endswith(".egg-info") for part in p.parts)}
        if actual != allowed or any((root / n).stat().st_nlink != 1 or (root / n).resolve() != root / n
                                    or _is_reparse_point(root / n) for n in allowed):
            raise ValueError("Unexpected or linked files. Extract a new verified copy of Core.")
    return items


def target_ok():
    if sys.implementation.name != "cpython" or struct.calcsize("P") != 8:
        return False
    arch = platform.machine().lower()
    if sys.platform == "win32":
        return (sys.version_info[:2] == (3, 14) and sys.version_info.micro >= 10
                and sys.version_info.releaselevel == "final"
                and arch in ("amd64", "x86_64"))
    if sys.platform.startswith("linux"):
        return sys.version_info >= (3, 10) and arch in ("amd64", "x86_64", "aarch64", "arm64")
    return False


def venv_python(work):
    if sys.platform == "win32":
        return work / "env" / "Scripts" / "python.exe"
    return work / "env" / "bin" / "python"


def open_work(out):
    if out is None:
        return Path(tempfile.mkdtemp(prefix="Ashen-", dir=ROOT.parent))
    folder = out.resolve()
    if folder.is_relative_to(ROOT):
        raise ValueError("Choose an unused path outside this checkout.")
    try:
        folder.mkdir(exist_ok=False, parents=True)
    except FileExistsError as exc:
        raise FileExistsError("That folder already exists. Choose a new name, or reopen Gallery.html inside it.") from exc
    return folder


def dependency_args(wheels):
    if not wheels:
        raise ValueError("Check the staged wheels first.")
    source = ["--no-index", "--find-links", str(wheels)]
    return ["install", *source, "--only-binary=:all:", "--require-hashes",
            "-r", "windows-build.lock", "-r", "windows-runtime.lock"]


def start(out=None, wheels=None, verify_only=False, download=False, stage_only=False):
    items = verify()
    print(f"Verified {len(items)} source files.", flush=True)
    if verify_only:
        return
    if not target_ok():
        raise ValueError("Requires Windows x64 (CPython 3.14.10+) or 64-bit Linux (CPython 3.10+).")
    if (wheels is not None) == download:
        raise ValueError("Choose --wheelhouse with local wheels, or --download only after consent.")
    if stage_only and not download:
        raise ValueError("Staging needs explicit download consent.")
    policy = runpy.run_path(str(ROOT / "safe_setup.py"))
    policy["preflight"]()
    if wheels is not None:
        wheels = policy["local_folder"](wheels)
        if not wheels.is_dir():
            raise ValueError("Missing local wheel directory.")
    work = open_work(out)
    print("Work folder:", work, flush=True)
    source = work / "source"
    for name, data in items.items():
        dest = source / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_bytes(data)
    for name in ["first_shot.py", "SOURCE.sha256"]:
        (source / name).write_bytes((ROOT / name).read_bytes())
    for script in ("shot.py", "scene.py", "gallery.py", "watch.py", "AGENTS.md", "START_HERE.md"):
        (work / script).write_bytes(items[script])
    py = venv_python(work)
    receipt = dict(snapshot=EXPECTED, python=platform.python_version(), platform=sys.platform, steps=[], passed=False)

    def save():
        (work / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    def run(label, exe, *args, cwd=work):
        print(label, flush=True)
        step = dict(step=label, exit=None)
        receipt["steps"].append(step)
        save()
        child = dict(os.environ, PIP_CONFIG_FILE=os.devnull, TEMP=str(work / "temp"), TMP=str(work / "temp"))
        proc = subprocess.run([str(exe), "-I", "-B", *map(str, args)], cwd=cwd,
                              env=child, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        log = work / (label + ".log")
        log.write_bytes(proc.stdout)
        step["exit"] = proc.returncode
        save()
        if proc.returncode:
            hint = {
                "01-env": "Check this Python includes venv and pip.",
                "02-locks": "Check access to the locked wheels, or supply a complete --wheelhouse.",
                "03-source": "Check the build tools and use a short writable path.",
                "04-check": "Check installed versions against both locks.",
                "05-device": "Graphics check failed. Inspect the active desktop/EGL GL context.",
                "06-tests": "Regression failed. Keep this result separate.",
                "07-render": "Check free space, file access and the camera settings.",
            }[label]
            raise RuntimeError(f"{hint} Read TESTING.md or LINUX.md. Local detail in {log}")
        return proc.stdout.decode("utf-8", errors="replace")

    (work / "temp").mkdir()
    run("01-env", sys.executable, "-m", "venv", work / "env")
    pip = ["-m", "pip", "--no-cache-dir", "--isolated", "--no-input", "--disable-pip-version-check"]
    if sys.platform.startswith("linux"):
        if stage_only:
            raise ValueError("--stage-only is only used with the Windows binary locks.")
        if wheels is not None:
            run("03-source", py, *pip, "install", "--no-index", "--find-links", wheels, source)
        else:
            run("03-source", py, *pip, "install", source)
        run("04-check", py, *pip, "check")
    else:
        wheels, finish = policy["prepare"](work, py,
            [source / "windows-build.lock", source / "windows-runtime.lock"], wheels, download, stage_only)
        if stage_only:
            print("Verified package files only. No project or pictures ready.", wheels)
            return
        run("02-locks", py, *pip, *dependency_args(wheels), cwd=source)
        finish()
        run("03-source", py, *pip, "install", "--no-index", "--no-build-isolation",
            "--no-deps", source)
        run("04-check", py, *pip, "check")
        finish()
    doctor = json.loads(run("05-device", py, "-m", "ashen_core", "doctor"))
    if doctor.get("passed") is not True:
        raise RuntimeError("Graphics check failed")
    receipt["device"] = doctor["device"]
    tests = run("06-tests", py, "-m", "unittest", "discover", "-s", source / "tests", "-v")
    if not tests.strip().endswith("OK"):
        raise RuntimeError("Expected all tests to pass.")
    import re as _re
    _m = _re.search(r"Ran (\d+) tests in ", tests)
    receipt["tests"] = int(_m.group(1)) if _m else 12
    run("07-render", py, "shot.py", "Take 1")
    check = json.loads((work / "Take 1" / "checks.json").read_text(encoding="utf-8"))
    if check["device"] != receipt["device"] or check["distinct_frames"] != 6:
        raise RuntimeError("Unexpected device or frame count")
    if not (work / "Gallery.html").is_file() or not (work / "Take 1/portrait.png").is_file():
        raise RuntimeError("Missing portrait or gallery. Check the rendered files.")
    receipt["passed"] = True
    save()
    print("Rendered with", receipt["device"]["GL_RENDERER"], "in", work / "Take 1")
    print("Your copper sunset picture is ready:", work / "Take 1" / "portrait.png")
    print("Ask before the full five-second film. Keep the original and wait for direction.")
    print("Continue in", work / "START_HERE.md")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--wheelhouse", type=Path)
    cli.add_argument("--verify-only", action="store_true")
    cli.add_argument("--download", action="store_true", help="Allow PyPI downloads")
    cli.add_argument("--stage-only", action="store_true", help="With --download, stage checked wheels only (Windows)")
    opts = cli.parse_args()
    try:
        start(opts.out, opts.wheelhouse, opts.verify_only, opts.download, opts.stage_only)
    except PermissionError:
        cli.exit(1, "Access denied. Try a new writable folder outside the checkout. See TESTING.md.\n")
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError, ImportError) as error:
        cli.exit(1, str(error) + "\n")
