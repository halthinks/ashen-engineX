# Ashen Engine X (`v0.3.0`)

**Cross-platform 3D cinema renderer with native macOS Metal + zero-copy IOSurface VideoToolbox, headless Linux EGL/X11/OSMesa, macOS CGL, and Windows WGL backends.**

Apache-2.0 fork of Ashen Engine adding full 14-extension Khronos glTF 2.0 GGX PBR shading, `RGBA16F` 5-mip Jimenez HDR bloom, `.hdr`/`.exr` equirectangular IBL, and direct zero-PNG 4K/8K H.264, HEVC (`hvc1`), and 10-bit Apple ProRes 422 video export.

## Quick Install (`v0.3.0`)

Download verified release archives (`Ashen-Core-X-0.3.0.zip`, Python wheel, sdist, and `SHA256SUMS.txt`) from [Releases (`v0.3.0`)](https://github.com/halthinks/ashen-engineX/releases/tag/v0.3.0), or install directly from the release tag:

```bash
pip install "git+https://github.com/halthinks/ashen-engineX.git@v0.3.0#subdirectory=Ashen Core"
ashen doctor
```

For headless Linux setup and GPU backend diagnostics, see [LINUX.md](LINUX.md) and `scripts/setup_linux.sh`.

## What's in `v0.3.0`

- **GPU Backends**: Native macOS `Metal.framework` rasterizer (`ASHEN_GL_BACKEND=metal` / `--backend metal`, 13 MSL 2.4 shaders, `0.26s` cold compile), universal Apple Silicon / Intel macOS OpenGL 4.1 Core (`CGL`, CPython 3.10–3.15+), headless Linux OpenGL 3.3 Core (`EGL` / `X11` / `OSMesa`), and Windows `WGL`.
- **14-Extension Khronos glTF 2.0 PBR & HDR Bloom**: Cook-Torrance GGX PBR + ACES filmic tone mapping within OpenGL Core's 16-sampler hardware budget, covering `KHR_materials_clearcoat`, `KHR_materials_emissive_strength` (with `RGBA16F` 5-mip Jimenez physical HDR bloom), `KHR_texture_transform`, `KHR_lights_punctual` (`directional` / `point` / `spot`), MikkTSpace `TANGENT` `VEC4`, `KHR_materials_ior`, `KHR_materials_transmission`, `KHR_materials_volume` (Beer-Lambert absorption), `KHR_materials_sheen` (Charlie microfiber cloth), `KHR_materials_specular`, `KHR_materials_iridescence` (Belcour & Barla thin-film Airy interference), `KHR_materials_unlit`, `KHR_materials_anisotropy`, `KHR_materials_dispersion` (Abbe chromatic prism glass), and `KHR_materials_diffuse_transmission` (subsurface scattering), plus `TEXCOORD_0`/`TEXCOORD_1` AO lightmaps, `alphaMode` (`OPAQUE` / `MASK` / `BLEND`), and zero-dependency `.hdr` / `.exr` IBL (`EnvironmentMap`, `load_hdr`, `load_exr`).
- **Zero-Copy Hardware Video Export**: Direct `IOSurface` / `CVPixelBufferPool` / `CVMetalTextureCache` -> `AVAssetWriter` (`VideoToolbox` H.264, HEVC, and 10-bit ProRes 422) on Apple Silicon, plus zero-PNG FFmpeg piping (`render_video`, `ashen stream`, `ashen encode --codec`) with NVIDIA NVENC and BT.709 color tagging, `Camera(..., roll=...)` banking, and linear-light temporal motion blur (`--subframes 1..128`).
- **Showcases & Benchmarks**: `examples/pbr_studio_demo.py`, `examples/glb_prores_studio.py`, `examples/velvet_volume_iridescence_4k_prores.py`, `examples/anisotropy_dispersion_4k_prores.py`, `examples/diffuse_transmission_4k_prores.py`, `examples/emissive_strength_hdr_bloom_4k_prores.py`, `examples/nvenc_8k_stream.py`, and `examples/benchmark_gpu_nvenc.py`.
- **Dual-Platform Verification**: Verified at **91/91 tests passing** across all **7/7** `scripts/verify_release.sh` stages on both **Apple Silicon M6 Metal** (`macOS 26.6.2`, CPython `3.15.0`) and **headless Linux EGL** (CPython `3.13.5`), producing byte-identical `Ashen-Core-X-0.3.0.zip`.

## Cross-Platform `full14` Benchmarks (`2048` Shadow, All 14 glTF 2.0 Extensions)

| Platform & Backend | `1080p` Raw / H.264 / HEVC / ProRes | `4K UHD` Raw / H.264 / HEVC / ProRes | `8K UHD` Raw / HEVC / ProRes |
| :--- | :--- | :--- | :--- |
| **Apple Silicon M6** (`Metal` + zero-copy `VideoToolbox`) | `89.30` / **`87.90`** / **`76.42`** / **`72.44` fps** | `49.29` / **`52.54`** / **`52.16`** / **`47.57` fps** | `18.15` / **`16.21`** / **`19.40` fps** |
| **NVIDIA RTX PRO 6000 Blackwell** (`EGL` + `NVENC`) | `70.76` / `49.38` / `48.64` / `46.80` fps | `60.45` / `34.74` / `34.46` / `25.79` fps | `10.70` / `4.67` / — fps |
| **NVIDIA L4** (`EGL` + `NVENC`) | `26.88` / `19.06` / `19.11` / `16.06` fps | `16.10` / `11.63` / `11.52` / `7.62` fps | `3.27` / `1.68` / — fps |
| **NVIDIA Tesla T4** (`EGL` + `NVENC`) | `22.52` / `17.92` / `17.71` / `16.46` fps | `16.11` / `10.77` / `10.91` / `6.08` fps | `3.26` / `1.66` / — fps |

*(With `RGBA16F` 5-mip HDR bloom on `--scene full14_bloom`, Apple M6 Metal reaches `131.84 fps` 1080p H.264 VT, `70.43 fps` 4K H.264 VT, and `21.93 fps` 8K ProRes 422 VT.)*

**What would you like the audience to see?** Describe a shot in your own language. You can start with your own idea or try a film below.

Give a trusted assistant on your Windows PC the repository link and your idea. With your permission it can read this page and [ONBOARDING.md](ONBOARDING.md) and help you get the named downloads. Already have the files or a project? Open that folder instead.

Your assistant needs to open files, run commands and see pictures on this PC. It should explain each wait and ask before downloads, installation, graphics checks or a full film. You can pause at any time.

**For developers** · [Browse the Core source](Ashen%20Core/src/ashen_core/) or [send a pull request](CONTRIBUTING.md). To make a film, use the named downloads below.

## Two ways to begin

**Through the arch** · Fly over a stone bridge into a city on fire. Eight seconds in Full HD. Uses [Ashen-Core-0.1.0rc6.zip](https://github.com/nkieswetter/ashen-engine/releases/download/v0.1.0rc6/Ashen-Core-0.1.0rc6.zip) and [Ashen-Bridge-0.1.0rc6.zip](https://github.com/nkieswetter/ashen-engine/releases/download/v0.1.0rc6/Ashen-Bridge-0.1.0rc6.zip).

> Help me make the original Bridge flight. Show me the full-size picture under the arch, then ask before making the film. Let me watch it on its own before I decide what to change.

**A quicker sunset** · Glide towards a copper ring over the water. Five seconds with [Ashen-Core-0.1.0rc6.zip](https://github.com/nkieswetter/ashen-engine/releases/download/v0.1.0rc6/Ashen-Core-0.1.0rc6.zip) alone.

> Help me make the copper sunset film. Show me the first picture and ask before making the whole film. Keep every take and let me direct the changes.

## Watching and coming back tomorrow

**Play my film** opens the original. For Bridge, your assistant may also offer a smaller Full HD MP4 without installing anything. If you ask for that copy, try it first.

Tomorrow, open your saved film in a compatible desktop player. Chrome or Edge can also open the original WebM. If playback pauses, try another local player. Keep the whole project and tell your assistant which take to continue.

## For your assistant

Read both guides with permission. A repository link is a valid start. Follow the visitor’s idea in their language. If undecided with both kits, recommend the flight and offer the quicker sunset. Wait for their choice. Keep diagnostics private. Show a full-quality picture, then the approved film alone. Wait for their reaction.

If you can’t work on or inspect this PC, explain why. Give one short handoff in their language, starting with their exact idea and repository address or folder. Ask them to open it in a trusted local assistant. Permissions start again there.

> Help me make this shot on my PC. Read both guides, check the files and ask before downloading, installing, using graphics or making the whole film. Keep every take.

## Windows · Upstream 0.1.0rc6 baseline (pre-fork)

Use the named upstream assets in [Releases](https://github.com/nkieswetter/ashen-engine/releases/tag/v0.1.0rc6) (note: those upstream `0.1.0rc6` archives predate `ashen-engineX 0.3.0` macOS Metal, Linux EGL, PBR, 3D mesh loader, and MP4/ProRes features). Have the assistant check the sizes below and compare each ZIP’s SHA-256 with the [owner’s independent fingerprints](https://ashenengine.com/help/ashen-rc6.sha256) and any separate pins before extraction. Stop and [get help](https://ashenengine.com/help/) if anything is missing or different. The named ZIPs include editable source. For a verified Windows setup, skip GitHub’s automatic source archives and Code → Download ZIP.

Core is 2,677,544 bytes. Bridge is 72,111,117 bytes. Allow 1 GB for Core or 5 GB for both and two flights. Use Windows x64, compatible graphics and a supported 64-bit Python 3.14. Built-in graphics can work. Your assistant can check for you.

If Python is missing or unsuitable, ask your assistant to check whether it can already use PowerShell 7 on this PC for setup. If it can’t, pause and [get help](https://ashenengine.com/help/). You can still plan your film.

Ashen needs no account. Downloads and some trust checks need internet. Once prepared, you can edit, make and play films locally offline. Check your assistant’s own connection, privacy, sharing and costs.

## What you can use

See [LICENSE](LICENSE) (and `Ashen Core/LICENSE.txt`), [NOTICE](NOTICE), [Ashen Core/NOTICES.md](Ashen%20Core/NOTICES.md), `Ashen Core/CC-BY-4.0.txt`, and `Ashen Core/WHAT_CAN_I_DO.md`. Apache-2.0 covers eligible original software and guide text as listed. CC BY 4.0 covers the named pictures and textures. The USGS terrain and separately installed dependencies have their own terms. Keep the appropriate notices and attribution with anything you share.

Copyright 2026 Nick

Ashen Engine was created and directed by Nick, with AI-assisted development. Fork modifications (`ashen-engineX` 0.3.0) Copyright 2026 `halthinks` under Apache-2.0 — see [NOTICE](NOTICE) and [Ashen Core/NOTICES.md](Ashen%20Core/NOTICES.md).

[Fork Issues](https://github.com/halthinks/ashen-engineX/issues) · [Upstream Help](https://ashenengine.com/help/) · [Upstream Contact](mailto:support@ashenengine.com)
