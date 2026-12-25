# Setup and recovery · Windows x64 · 0.1.0rc6

> **Upstream baseline note:** This guide documents the locked Windows x64 `0.1.0rc6` workflow (12 original core tests). For `ashen-engineX 0.2.1` headless Linux EGL setup and full release verification (`scripts/verify_release.sh`), see the root `LINUX.md`.

These are reference steps for a trusted local assistant. Use [AGENTS.md](AGENTS.md) for the conversation. Explain the next visible result in ordinary words and wait for each necessary permission. Do not give beginners a list of commands.

## Verify before running anything

- Check each entire ZIP against the owner’s independently confirmed SHA-256 and any separate pins. Use Ashen-Core-0.1.0rc6.zip alone or add Ashen-Bridge-0.1.0rc6.zip. An adjacent checksum or manifest cannot authenticate itself. Check sizes, safe paths, case collisions, duplicates, CRCs, links, exact membership, SOURCE.sha256 and KIT.sha256 where applicable. Extract completely including dotfiles into a short fresh local folder. Stop on missing, extra, mixed, linked or altered files. Inspect code before executing it. Never bypass a check.
- Use ordinary permissions on Windows x64. Allow 1 GB for Core or 5 GB for both and two flights. Recheck space before each job. Use unused local project names outside both sources. Keep all previous folders, caches and installations. Never scan unrelated folders or upload a scene, media or private logs.
- Check trusted registered or known full paths without opening WindowsApps or Store aliases. Establish provenance independently. Check a valid Python Software Foundation Authenticode signature and trusted installation sources before running the executable. If authenticity or suitability is uncertain, stop that route. Use a maintained final 64-bit x64 CPython in the 3.14 line from 3.14.10 onward with pip, venv and the official bundled ensurepip. Use the full base executable path as $python. In PowerShell check locally first.

~~~powershell
Get-AuthenticodeSignature -LiteralPath $python | Select-Object Status,SignerCertificate
~~~

After verifying the publisher, use this check. Stop on failure.

~~~powershell
& $python -I -B -c "import platform,struct,sys,venv,pip,ensurepip;print(sys.executable,sys.version,platform.machine(),pip.__version__,ensurepip.version());sys.exit(0 if sys.platform=='win32' and sys.implementation.name=='cpython' and sys.version_info[:2]==(3,14) and sys.version_info.micro>=10 and sys.version_info.releaselevel=='final' and platform.machine().lower() in ('amd64','x86_64') and struct.calcsize('P')==8 else 1)"
~~~

Base pip is never used for the package request. Both launchers verify the bundled seed before creating a fresh environment and check the new interpreter’s actual pip against the trusted wheel before any PyPI contact. Accepted seed versions are 26.2.2, 26.3 and 26.3.1 with exact hashes. Unknown or newer seeds stop to prevent unintended downgrades. All installs use verified local binary files and finish on 26.3.1. Confirm package-checks.json, both locks, installed versions and pip check. Never substitute a pin or use an old pip online. See the [Python advisory](https://discuss.python.org/t/information-for-python-users-regarding-emudhra-emsign-ca-certificate-security-incident/109576/1).

## No suitable Python

Use a fresh folder and a separate decision. “Ashen needs a current Python. May I get the Python Software Foundation’s Windows package from NuGet, about 16 MB, and unpack it in a new local folder just for this project? It won’t replace your programs. We can pause instead.” Give the actual path and explain trust checks may need internet. With an approved local package, ask to unpack it without a download. Check current suitability before either option. Use the verified Core source and PowerShell 7. If unavailable, do not install another tool or change execution policy. Follow the reviewed commands in recover_python.ps1 in a permitted PowerShell 7 session or pause this route.

~~~powershell
$python = & .\recover_python.ps1 -NewFolder "..\My Python" -Download
~~~

For an approved cached archive use this alternative with its absolute local path in $archive.

~~~powershell
$python = & .\recover_python.ps1 -NewFolder "..\My Python" -Archive $archive
~~~

The script checks the official PSF python 3.14.11 NuGet package hash, fresh local paths, tools/python.exe hash, valid PSF signature, pip 26.3 seed hash, interpreter and modules. Never continue on error. Repeat the local suitability check with the returned full path. No administrator access, PATH change, global install or activation.

## Packages and consent

Ask before fetching and separately before installing. Say which files are already here. “May I download the eight checked packages Ashen needs from PyPI? They take about 23 MB. I’ll keep them in this new project. If you decline, I can use a complete verified local set or pause.” Bridge has its own nine-file decision instead. Use pypi.org and files.pythonhosted.org only. Name the real destination, temporary files and effects. The installation creates an isolated env under the project. Never infer consent from earlier jobs. Ashen can work locally offline afterward. An assistant may still require internet and charge separately.

For local use set $wheels to an absolute unlinked local folder with only the matching eight Core wheels or nine Bridge wheels including SciPy. Check exact SHA-256 against windows-build.lock, windows-runtime.lock and for Bridge also Bridge/scipy.lock. No URLs, network shares, extra files or links. If incomplete, stop or seek approval for a complete new download. No automatic fallback. Retain notices. For deliberate manual staging use the same launcher with --download --stage-only under a separate fresh destination after agreeing to the download and temporary environment. It makes a checked Wheels directory without installing the locked packages or using graphics. Use that directory with the local option in a new project. Never run an unverified pip download command.

## Graphics and commands

With permission, list display names using Get-CimInstance Win32_VideoController. Explain built-in graphics can be enough. Ask about preference if relevant. Listing hardware doesn’t show the active OpenGL device. Require hardware desktop OpenGL 3.3, depth textures and four samples. Ask before the doctor, tests or pictures. “Setup tests your graphics and makes the first pictures. The fan may speed up. May I do that?” A no stops graphics work. Offer planning or file checks. There is no supported CPU-only film mode or device picker. If a required device can’t be assured, pause. Do not change Windows or driver settings. Confirm the actual doctor and take devices. Speed and sharpness are separate.

From the verified Core source use the first command for a graphics-free source check. After permissions run **one** setup option. Replace the example project name if needed. Check every exit.

~~~powershell
& $python -I -B .\first_shot.py --verify-only
~~~

Local setup

~~~powershell
& $python -I -B .\first_shot.py --wheelhouse $wheels --out "..\My film"
~~~

Only for an approved download

~~~powershell
& $python -I -B .\first_shot.py --download --out "..\My film"
~~~

Return to AGENTS.md in the printed project. For Bridge use its own BRIDGE.md instead of running Core setup as well. Do not start the full film without a separate yes.

## Troubleshooting

| What happened | What to do |
|:--|:--|
| Only chat is available | Open the trusted folder in an assistant with local command and image access. |
| Windows cannot find `py` | Look for an existing full CPython path. Check the version and architecture below. If none qualifies, follow the folder recovery below. |
| Cannot find `first_shot.py` | Extract the complete archive. Open the folder containing that file, or use its quoted absolute path. Check `.gitattributes` was kept. |
| Checksum or missing file | Obtain a fresh verified copy in a new folder. Do not edit hashes or disable checks. The manifest detects changes. It cannot authenticate itself or the launcher. Confirm the exact revision independently with the owner. |
| Cannot write or destination exists | Choose a short new path outside the source with `--out`. Never erase a take. If the gallery is locked, close the file that holds the lock and rebuild with `& $py -I -B .\gallery.py` in the work folder. |
| 01 · Environment | Check Python includes pip and venv. No activation, administrator rights or security changes are needed. |
| 02 · Packages missing or unavailable | Use all eight matching binary wheels with both unmodified locks. A network error or unavailable pin is a setup failure. Never substitute another graphics binding. |
| 03–04 · Build or import | Check free space, the short path and both locks. Use the same environment’s Python for every step. Retry a clean setup in a new location. |
| 05 · Graphics | Read the doctor error on this PC. Retry on a local desktop with the intended Python. If a supported graphics context is still unavailable, ask the owner to open a session with a compatible desktop driver. Leave driver and device settings alone. |
| 06 · Regression | Confirm the unchanged source, device and all 12 cases. Keep the failing test name and a short sanitised description. A partial pass cannot qualify the install. |
| 07 · Render or gallery | Check disk space, permissions and the last completed output. A dark or empty picture calls for a check of the eye, aim, Z height, lens and clipping. Use a new take for the retry. |
| Movie command unavailable | Open the gallery or import the numbered sequence at its recorded rate. No encoder is required to render. |

### Optional checks from the source root

Use the completed environment's absolute Python path as `$py`.

~~~powershell
& $py -I -B .\test_first_shot.py -v
& $py -I -B .\test_ordered.py -v
~~~

### Repeat checks inside a completed work folder

```powershell
$py = (Resolve-Path ".\env\Scripts\python.exe").Path
& $py -I -B -m pip check
& $py -I -B -m ashen_core doctor
& $py -I -B -m unittest discover -s source/tests -v
& $py -I -B .\shot.py "Repeat"
```

Compare matching takes on the same device. Across adapters compare framing, shadows and reflections. Exact bytes can vary. For suspected sampling limits a one-sample diagnostic can help isolate the cause. Keep it separate from the required four-sample check.
