# Ashen Core · 0.3.0 (ashen-engineX fork of 0.1.0rc6)

Copyright 2026 Nick

Ashen Engine was created and directed by Nick, with AI-assisted development.

## Apache License, Version 2.0

The Apache License, Version 2.0 applies to Nick’s eligible original contributions to the engine, ordered passes, shaders, launcher, scripts, tests, build and source configuration, the four examples (Meridian House, Colonnade, Courtyard and Mobile), editable scene and shot templates, and original guide and notice prose in both locations. See the [complete licence](LICENSE.txt), [official text](https://www.apache.org/licenses/LICENSE-2.0.txt) and the NOTICE file. Supplied as is, without warranties or conditions except as the licence or law requires. No trade mark grant beyond the licence. This edition revises setup, viewing, guidance, notices and verification references. Viewing copies use the existing, separately installed Pillow dependency. No codec binary is included. In upstream 0.1.0rc6 the rendering logic was unchanged; fork modifications in ashen-engineX 0.3.0 are itemized below.

## Fork modifications (ashen-engineX · 0.3.0)

Modified in 2026 by `halthinks` ([halthinks/ashen-engineX](https://github.com/halthinks/ashen-engineX)) from Ashen Core `0.1.0rc6` under the Apache License, Version 2.0:

- Native macOS Apple Silicon `Metal.framework` offscreen GPU rasterization backend (`ASHEN_GL_BACKEND=metal`, `--backend metal`) with pre-transpiled static MSL 2.4 shaders (`shaders/metal/*.metal`, `metal_manifest.json`), ARM64 NEON unified-memory readback, `2x`/`4x` `texture2d_ms` MSAA resolve, and zero-copy `IOSurface` / `CVMetalTextureCache` / `AVAssetWriter` direct hardware `VideoToolbox` video streaming (`h264_videotoolbox`, `hevc_videotoolbox`, `prores_videotoolbox`) in `metal_backend.py`, `_metal_bridge.m`, `renderer.py`, and `output.py`.
- Headless Linux OpenGL 3.3 context auto-selection (`egl`, `x11`, `osmesa`) and GPU `device_index` routing in `renderer.py` and `cli.py`, plus Python 3.10+ portability across `pyproject.toml`, `first_shot.py`, `safe_setup.py`, and `watch.py`.
- BT.709 / FFmpeg 8 H.264, HEVC (`hvc1`), and 10-bit ProRes 422 video encoding (including NVIDIA NVENC and macOS Apple Silicon VideoToolbox hardware encoders) and zero-PNG direct pipe streaming (`render_video`, `encode_mp4`, `ashen stream`, `ashen encode`, `ashen sequence --mp4 --no-pngs`) in `output.py` and `cli.py`.
- Optional Cook-Torrance GGX physically based shading (`Scene(pbr=True)`), clearcoat, emissive, ambient-occlusion, and `OPAQUE`/`MASK`/`BLEND` alpha material channels, HDR equirectangular (`.hdr` / `.exr`) and procedural studio softbox IBL, opposing fill light, 5-mip `RGBA16F` Jimenez dual-filter HDR bloom (`bloom_strength`, `bloom_threshold`, `bloom_knee`, `bloom_radius`), and ACES filmic tone mapping in `scene.py`, `renderer.py`, `shaders/sky.frag`, `shaders/depth.frag`, `shaders/surface.vert`, `shaders/surface.frag`, `shaders/bloom_down.frag`, `shaders/bloom_up.frag`, and `shaders/bloom_composite.frag`.
- Native Wavefront OBJ, binary/ASCII STL, binary glTF 2.0 (`.glb` with `TEXCOORD_0`/`TEXCOORD_1` UVs, embedded PBR/cotangent-normal/occlusion/clearcoat textures, `KHR_texture_transform`, `KHR_materials_clearcoat`, `KHR_materials_emissive_strength`, `TANGENT` `VEC4` MikkTSpace normal mapping, `KHR_materials_ior`, `KHR_materials_transmission`, `KHR_materials_sheen`, `KHR_materials_specular`, `KHR_materials_volume`, `KHR_materials_iridescence`, `KHR_materials_unlit`, `KHR_materials_anisotropy`, `KHR_materials_dispersion`, `KHR_materials_diffuse_transmission`, and `KHR_lights_punctual`), and Radiance RGBE (`.hdr`) / OpenEXR v2 (`.exr`) environment loaders in `loaders.py` (`load_obj`, `load_stl`, `load_glb`, `load_hdr`, `load_exr`, `load_environment`, `TextureMap`, `EnvironmentMap`, `UVTransform`, `PunctualLight`, `GlbAsset`, `Scene.add_light`, and `Scene.add_asset`), plus PEP 639 SPDX packaging metadata.

All fifteen CC BY 4.0 teaching illustrations by Nick (`pictures/*.jpg` and `src/ashen_core/docs/pictures/*.jpg`) remain unmodified.

## Creative Commons Attribution 4.0 International

Fifteen named teaching files (arrival and lapis share one view, original and sun-west another) with reduced views from Ashen Core in `pictures/` and the identical copies in `src/ashen_core/docs/pictures/` (installed under `ashen_core/docs/pictures/`).

approach.jpg, arch-high.jpg, arch-low.jpg, arrival.jpg, bare.jpg, copper.jpg, harp.jpg, lapis.jpg, lens.jpg, lower.jpg, morning.jpg, orbit.jpg, original.jpg, sun-east.jpg, sun-west.jpg.

These specified illustrations or textures are by Nick, Copyright 2026 Nick, from Ashen Core 0.1.0rc6. They are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [full legal text](CC-BY-4.0.txt), including section 5. Supplied as is, without warranty. When sharing, credit Nick, identify the source, retain supplied credits, copyright, licence and disclaimer references, link the licence and retain a supplied source link where reasonably practicable. Indicate changes and retain earlier change information. Respect reasonable removal requests under the licence. No endorsement, claim of exclusivity or further restriction on recipients’ licensed rights.

## Separately installed software

Use windows-build.lock and windows-runtime.lock. Version lists, lock values, checksums and inventories identify files. They do not relicense upstream components.

- glcontext 3.1.0 — MIT. Native context binding.
- moderngl 5.13.0 — MIT. Requires glcontext >=3.
- numpy 2.5.4 — BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0. OpenBLAS, LAPACK, libgfortran, GCC runtime exception, SVML, MSVC runtime and subcomponent notices.
- packaging 26.4 — Apache-2.0 OR BSD-2-Clause. Alternative terms, retain both texts.
- pillow 13.0.0 — MIT-CMU. Imaging and codec notices including FreeType, JPEG, TIFF, WebP, zlib.
- pip 26.3.1 — MIT. Vendored packages including certifi, packaging and urllib3.
- setuptools 84.2.1 — MIT. Vendored packages and NOTICE files.
- wheel 0.48.0 — MIT. Requires packaging >=24.

These wheels are installed separately. Retain their original licences, copyright, component and attribution notices including vendored libraries, codecs and compiler runtimes. See each wheel’s .dist-info and bundled notices. Review the full upstream conditions before redistributing dependencies. Python and its components retain their own terms. No interpreter, third-party wheel, encoder or driver is supplied.

[What can I do?](WHAT_CAN_I_DO.md) · Upstream 0.1.0rc6 questions or reports: support@ashenengine.com · Fork (`ashen-engineX` 0.3.0) issues: https://github.com/halthinks/ashen-engineX/issues. Omit personal details, credentials and private logs.
