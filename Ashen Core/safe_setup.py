# Modified in 2026 by halthinks (ashen-engineX 0.2.0) from Ashen Core 0.1.0rc6:
# added 64-bit Linux (x86_64/arm64) CPython 3.10+ preflight and Python 3.10 sha256 fallback.
"""Shared RC6 setup checks (Windows locked + Linux portable)."""
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import sysconfig
import zipfile

PIN = "26.3.1"
# Exact stable releases only. Refuse unknown bootstraps, including a newer pip
# that an installation of this lock would downgrade.
WHEELS = {
    "26.2.2": "fd7f4dfa8190e014013b9f08f3e973f4e4c26ffd179a204895533a7254813a70",
    "26.3": "f3b60b20ffaadd4415ed7957212a38ac63fa4c5fa375bd0f4a797777940fad13",
    PIN: "5a08f47025d7d2502ca1434017098ba9ad26ab253cbfde8065aa4accc0d22afb",
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(p):
    with p.open("rb") as f:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(f, "sha256").hexdigest()
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
        return h.hexdigest()


def plain(p):
    st = p.lstat()
    reparse = getattr(st, "st_file_attributes", 0) & 1024
    return (p.is_file() and not p.is_symlink() and p.resolve() == p
            and p.stat().st_nlink == 1 and not reparse)


def compatible():
    if sys.implementation.name != "cpython" or sys.maxsize <= 2**32:
        return False
    arch = platform.machine().lower()
    if sys.platform == "win32":
        return (arch in ("amd64", "x86_64")
                and sys.version_info[:2] == (3, 14) and sys.version_info.micro >= 10
                and sys.version_info.releaselevel == "final")
    if sys.platform.startswith("linux") or sys.platform == "darwin":
        return arch in ("amd64", "x86_64", "aarch64", "arm64") and sys.version_info >= (3, 10)
    return False


def check_seed(version, wheel):
    require(version in WHEELS, "Unapproved pip bootstrap. Stop before downloads. See TESTING.md.")
    require(plain(wheel) and sha(wheel) == WHEELS[version], "Unexpected bootstrap wheel. Stop setup.")


def preflight():
    if sys.platform.startswith("linux") or sys.platform == "darwin":
        require(compatible(), "Use 64-bit Linux or macOS (x86_64/arm64) with CPython 3.10 or later.")
        return {"python": platform.python_version(), "platform": sys.platform}, None
    require(compatible() and sys.prefix == sys.base_prefix and sys.flags.isolated and sys.dont_write_bytecode,
            "Use trusted Windows x64 base CPython 3.14.10 or later in 3.14 with -I -B.")
    import ensurepip
    import venv  # noqa: F401
    version = ensurepip.version()
    wheel = Path(ensurepip.__file__).parent / "_bundled" / f"pip-{version}-py3-none-any.whl"
    require(not sysconfig.get_config_var("WHEEL_PKG_DIR"), "Use an official bundled bootstrap.")
    check_seed(version, wheel)
    # The base pip is never used as a network client or modified.
    return {"python": platform.python_version(), "base_pip": metadata.version("pip"),
            "bootstrap": version, "bootstrap_sha256": sha(wheel)}, wheel


def check_project(python, wheel, expected):
    check_seed(expected, wheel)
    probe = """import sys,json,sysconfig,platform,importlib.metadata as md
print(json.dumps([sys.executable,sys.prefix,sys.base_prefix,platform.python_version(),
                  sysconfig.get_path('purelib'),md.version('pip')]))"""
    cmd = [str(python), "-I", "-B", "-c"]
    exe, root, base, ver, site, found = json.loads(subprocess.check_output(cmd + [probe]))
    site = Path(site)
    require(Path(exe) == python and Path(root) == python.parent.parent
            and Path(base) == Path(sys.base_prefix) and ver == platform.python_version()
            and site == Path(root) / "Lib/site-packages" and site.resolve() == site
            and found == expected, "Wrong project interpreter or pip. Stop before package access.")
    with zipfile.ZipFile(wheel) as z:
        names = {n for n in z.namelist() if n.startswith("pip/") and not n.endswith("/")}
        require("pip/__main__.py" in names, "Missing pip payload.")
        for name in names:
            p = site / name
            require(plain(p) and p.read_bytes() == z.read(name), "Installed pip differs from the verified wheel.")
        actual = {p.relative_to(site).as_posix() for p in (site / "pip").rglob("*")
                  if p.is_file() and "__pycache__" not in p.parts}
        require(actual == names, "Unexpected installed pip file.")
    origin, version = json.loads(subprocess.check_output(cmd + [
        "import pip,json;print(json.dumps([pip.__file__,pip.__version__]))"]))
    require(Path(origin) == site / "pip/__init__.py" and version == expected, "Unexpected active pip.")
    return version


def read_locks(paths):
    table = {}
    for file in paths:
        for line in file.read_text("ascii").splitlines():
            match = re.fullmatch(r"([\w-]+)==([\w.]+) --hash=sha256:([a-f0-9]{64})", line)
            require(match is not None, "Use the original binary locks.")
            name, version, digest = match.groups()
            require(name not in table, "Duplicate package lock.")
            table[name] = (version, digest)
    require(table.get("pip") == (PIN, WHEELS[PIN]), "Unexpected pip lock.")
    return table


def local_folder(folder):
    raw = Path(folder)
    require(not raw.is_symlink(), "Use an unlinked directory on a local disk.")
    folder = raw.absolute()
    if sys.platform == "win32":
        import ctypes
        require(folder.drive and not folder.drive.startswith("\\\\") and
                ctypes.windll.kernel32.GetDriveTypeW(str(folder.anchor)) in (2, 3)
                and folder.resolve() == folder and folder.is_dir()
                and not folder.lstat().st_file_attributes & 1024,
                "Use an unlinked directory on a local disk.")
    else:
        if sys.platform == "darwin":
            s_abs = str(folder)
            for root_link in ("/tmp/", "/var/"):
                if s_abs.startswith(root_link):
                    folder = Path("/private" + s_abs)
                    break
        require(folder.resolve() == folder and folder.is_dir() and not folder.is_symlink(),
                "Use an unlinked directory on a local disk.")
    return folder


def check_wheels(folder, table):
    folder = local_folder(folder)
    pending = {v[1]: (name, v[0]) for name, v in table.items()}
    result = {}
    for p in folder.iterdir():
        require(plain(p) and p.suffix == ".whl", "Only verified local wheels may be present.")
        pair = pending.pop(sha(p), None)
        require(pair is not None and p.name.startswith("-".join(pair) + "-"), "Unrecognised or damaged wheel.")
        result[pair[0]] = p
    require(not pending, "Missing locked wheels. Keep the folder and check the chosen set.")
    return result


def prepare(work, python, locks, wheels, download, stage_only=False):
    info, seed_wheel = preflight()
    require(bool(wheels) != download and not (stage_only and not download),
            "Select a verified local set or an explicitly approved download.")
    if sys.platform.startswith("linux") or sys.platform == "darwin":
        require(not stage_only, "--stage-only is only used with the Windows binary locks.")
        validated = None
        if wheels is not None:
            validated = local_folder(wheels)
            entries = list(validated.iterdir())
            require(bool(entries), "Wheelhouse directory is empty.")
            for p in entries:
                require(plain(p) and p.suffix == ".whl", "Only verified local wheels may be present.")
            info["local_wheels"] = {p.name: sha(p) for p in sorted(entries)}
        info["mode"] = "download" if download else "local"
        record = work / "package-checks.json"
        record.write_text(json.dumps(info, indent=2), encoding="utf-8")
        return validated, (lambda: None)
    table = read_locks(locks)
    info["project_seed"] = check_project(python, seed_wheel, info["bootstrap"])
    info["mode"] = "download" if download else "local"
    record = work / "package-checks.json"

    def save():
        record.write_text(json.dumps(info, indent=2), encoding="utf-8")

    save()
    if download:
        wheels = work / "Wheels"
        wheels.mkdir(exist_ok=False)
        local_folder(wheels)
        cmd = [str(python), "-I", "-B", "-m", "pip", "--isolated", "--no-cache-dir",
               "--no-input", "--disable-pip-version-check", "download",
               "--only-binary=:all:", "--no-deps", "--require-hashes",
               "--index-url", "https://pypi.org/simple", "--dest", str(wheels)]
        for path in locks:
            cmd.extend(["-r", str(path)])
        print("Project pip checked. Getting the approved packages from PyPI.", flush=True)
        subprocess.run(cmd, cwd=work, check=True, env=dict(os.environ, PIP_CONFIG_FILE=os.devnull))
    verified = check_wheels(wheels, table)
    info["verified_wheels"] = {p.name: sha(p) for p in sorted(verified.values())}
    save()

    def finish():
        info["installed_pip"] = check_project(python, verified["pip"], PIN)
        raw = subprocess.check_output([str(python), "-I", "-B", "-c",
            "import importlib.metadata as md,sys,json;print(json.dumps({p:md.version(p) for p in sys.argv[1:]}))",
            *table])
        info["installed"] = json.loads(raw)
        require(info["installed"] == {k: v[0] for k, v in table.items()}, "Installed versions differ from locks.")
        save()

    return Path(wheels), finish
