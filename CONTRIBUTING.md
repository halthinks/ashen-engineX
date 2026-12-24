# Contributing to Ashen Core (`ashen-engineX`)

This repository (`halthinks/ashen-engineX`) is an Apache-2.0 fork of `nkieswetter/ashen-engine` (`0.1.0rc6`). The [renderer and shaders](Ashen%20Core/src/ashen_core/), [examples](examples/), and [tests](Ashen%20Core/tests/) live here. Upstream Windows `0.1.0rc6` Bridge archives remain available in upstream [Releases](https://github.com/nkieswetter/ashen-engine/releases/tag/v0.1.0rc6).

## Propose a change

1. Open an issue on [halthinks/ashen-engineX](https://github.com/halthinks/ashen-engineX/issues) first to discuss larger changes (upstream `0.1.0rc6` notes remain at [Ashen Core/CONTRIBUTING.md](Ashen%20Core/CONTRIBUTING.md)). For a bug, include a minimal reproducer showing actual vs. expected behavior.
2. Fork this repository, create a branch from `main`, and make one focused change. Run `bash scripts/verify_release.sh` before submitting.
3. Open a pull request against `halthinks/ashen-engineX:main`. Explain what changed, how you tested it, and list the operating system, graphics device/backend, OpenGL version, Python version, and dependencies.

## Testing and credits

Use `bash scripts/verify_release.sh` on Linux (see [LINUX.md](LINUX.md)) and [TESTING.md](Ashen%20Core/TESTING.md) for the Windows baseline. `first_shot.py` verifies every file in `Ashen Core/SOURCE.sha256`, so any change inside `Ashen Core/` must mirror updated docs into `Ashen Core/src/ashen_core/docs/` and re-stamp `SOURCE.sha256` and `EXPECTED`.

Keep [licences and credits](Ashen%20Core/NOTICES.md) intact. Mark modified upstream files prominently under Apache-2.0 Section 4(b) and omit local environments, private logs, and credentials. Report [security concerns](Ashen%20Core/SECURITY.md) privately via GitHub Security Advisories.
