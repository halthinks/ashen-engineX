# Changelog

All notable changes to **Ashen Engine X** (`halthinks/ashen-engineX`) are documented in this file.

## v0.3.0 (2026-12-27)

Universal cross-platform Apple Silicon macOS **Native `Metal.framework` GPU + Zero-Copy `IOSurface` `VideoToolbox`** (`ASHEN_GL_BACKEND=metal`, `--backend metal`, plus backward-compatible `CGL` OpenGL 4.1 Core on CPython `3.10`–`3.15+`), headless Linux (`EGL` / `X11` / `OSMesa`), and Windows (`WGL`) release of **Ashen Engine X** (`ashen-core 0.3.0`).

- **Zero-External-Pip-Dependency Native macOS `Metal.framework` GPU Backend (`metal_backend.py`, `_metal_bridge.m`, `shaders/metal/`)**:
  - Adds a full ModernGL-compatible standalone `MetalContext` (`backend="metal"` / `ASHEN_GL_BACKEND=metal` / `ashen --backend metal`) compiled on demand via `/usr/bin/clang -dynamiclib -O3 -fobjc-arc` against macOS system frameworks (`Metal`, `Foundation`, `IOSurface`, `CoreVideo`, `CoreMedia`, `VideoToolbox`, `AVFoundation`) and cached by source SHA-256.
  - Bundles 12 pre-transpiled static MSL 2.4 shaders (`depth`, `sky`, `surface` across all 14 Khronos glTF 2.0 extensions & 16 fragment textures, `bloom_down`, `bloom_up`, `bloom_composite`) and `metal_manifest.json` (`0.26s` cold Apple GPU ISA compilation, `248x` faster than `CGL` LLVM CPU JIT), with an optional `glslangValidator`/`spirv-cross` runtime fallback for custom third-party GLSL 330 shaders (`examples/nvenc_8k_stream.py`).
  - Implements single-`MTLCommandBuffer` multi-pass frame encoding, `< 4 KiB` inline `setVertexBytes`/`setFragmentBytes` constant blocks, `Depth32Float` + `RG16Float` shadow MRT, non-destructive `2x`/`4x` `texture2d_ms<float>` MSAA box-filter resolve, hardware `MTLBlitCommandEncoder` mipmap pyramids, `RGBA16Float` 5-mip Jimenez HDR bloom, scissored sub-viewport clears (`ordered_v1`), and unified-memory (`MTLStorageModeShared`) ARM64 NEON (`vld4q_u8`/`vst3q_u8`) `RGBA8` -> `RGB8` readback.
- **Zero-Copy `IOSurface` / `CVMetalTextureCache` Metal-to-VideoToolbox Hardware Encoding (`_metal_bridge.m`, `output.py`)**:
  - Streams `Renderer._render_to_resolved()` directly from Metal `RGBA8Unorm` targets into `IOSurface`-backed `CVPixelBufferPool` (`MTLPixelFormatBGRA8Unorm`) textures and `AVAssetWriter` (`h264_videotoolbox` High `avc1`, `hevc_videotoolbox` Main `hvc1`, and 10-bit `yuv422p10le` `prores_videotoolbox` `apcn` with BT.709 colorimetry and `+faststart`), eliminating CPU pixel readback, `ffmpeg` stdin pipes, and `swscale` RGB-to-YUV conversion (`ASHEN_METAL_VIDEO_PIPE=ffmpeg` retains optional FFmpeg pipe fallback).
  - Sustains **`89.30` / `49.29` / `18.59 fps`** raw `full14` PBR raster (`135.31` / `63.33` / `20.09 fps` `full14_bloom`) and **`87.90` / `52.54` / `19.40 fps`** (`1080p` H.264 / `4K` H.264 `435.77 MP/s` / `8K` 10-bit ProRes 422 `643.77 MP/s`; up to **`70.43 fps` `4K` and `21.93 fps` / `727.67 MP/s` `8K` ProRes 422** on `full14_bloom`) on live Apple Silicon M6 (`21,515x` faster than `CGL` `Apple Software Renderer`).
- **Verification & Pixel Parity (`91/91` Tests)**:
  - Verified **`91/91` passing tests** (`6` manifest + `3` ordered + `82` unit/PBR/loader/red-team/Metal tests) across Apple Silicon M6 `Metal` (`macOS 26.6.2`, CPython `3.15.0`) and headless Linux `EGL`, with `Metal`-vs-`CGL` pixel parity of `MAE = 0.009 / 255` (`52.93 dB` PSNR) on `colonnade` and `MAE = 0.195 / 255` (`53.51 dB` PSNR) on `full14_bloom`.

## v0.2.9 (2026-12-26)

Universal cross-platform Apple Silicon / Intel macOS (`darwin` `CGL` OpenGL 4.1 Core, CPython `3.10`–`3.15+`), headless Linux (`EGL` / `X11` / `OSMesa`), and Windows (`WGL`) release of **Ashen Engine X** (`ashen-core 0.2.9`), adding an **`RGBA16F` Linear HDR Framebuffer & 5-Mip Jimenez Dual-Filter HDR Bloom Pipeline** for Khronos glTF 2.0 `KHR_materials_emissive_strength` (`> 1.0` linear HDR emitters and refractive glass bloom) strictly within OpenGL 3.3/4.1 Core's **16-sampler (`0..15`, `GL_MAX_TEXTURE_IMAGE_UNITS == 16`)** fragment shader budget, exact IEEE-754 linear `emissiveFactor` color preservation, native macOS Apple Silicon **VideoToolbox** hardware encoders (`h264_videotoolbox`, `hevc_videotoolbox`, `prores_videotoolbox`), and the 4K ProRes 422 HDR Bloom Observatory showcase (`examples/emissive_strength_hdr_bloom_4k_prores.py`).

- **`RGBA16F` Linear HDR Scene & 5-Mip Jimenez HDR Bloom (`Scene.bloom_*`, `shaders/bloom_*.frag`)**:
  - Adds fail-closed `Scene(bloom_strength=0.0, bloom_threshold=1.0, bloom_knee=0.5, bloom_radius=0.85)` controls; `bloom_strength == 0.0` retains the zero-overhead direct path while `bloom_strength > 0.0` renders into a cached half-float `RGBA16F` framebuffer (with MSAA `1`/`2`/`4` resolve and `RGBA16F` `scene_grab_map` capture so `KHR_materials_emissive_strength` emitters also bloom physically when viewed through `KHR_materials_transmission` / `KHR_materials_dispersion` glass).
  - Implements a 13-tap Jimenez dual-filter downsample with normalized Karis firefly suppression and quadratic soft-threshold knee (`shaders/bloom_down.frag`), 9-tap `3x3` isotropic tent-filter progressive upsample (`shaders/bloom_up.frag`), and pre-ACES linear HDR composite (`shaders/bloom_composite.frag`) adding zero samplers to `surface.frag` (`16/16`).
- **Exact Khronos glTF 2.0 `KHR_materials_emissive_strength` Linear Color Conformance (`Material.emissive_color`, `load_glb`)**:
  - Preserves exact IEEE-754 normalized linear `emissiveFactor` ratios via `Material.emissive_color` (eliminating 8-bit hex quantization and double-gamma distortion while keeping `Material.emissive` in true IEC 61966-2-1 sRGB hex) and enforces strict `[0.0, 1.0]` validation on 3-channel `emissiveFactor`.
- **Apple Silicon `VideoToolbox` Hardware Video Streaming (`output.py`, `cli.py`, `examples/benchmark_gpu_nvenc.py`)**:
  - Adds zero-PNG `h264_videotoolbox`, `hevc_videotoolbox` (`hvc1`), and 10-bit `prores_videotoolbox` (`yuv422p10le`, `apl0`) support across `render_video()`, `encode_mp4()`, `ashen stream`/`encode`/`sequence`, `examples/nvenc_8k_stream.py`, and live hardware encoder probing + `--scene full14_bloom` in `examples/benchmark_gpu_nvenc.py`.

## v0.2.8 (2026-12-26)

Universal cross-platform Apple Silicon / Intel macOS (`darwin` `CGL` OpenGL 4.1 Core, CPython `3.10`–`3.15+`), headless Linux (`EGL` / `X11` / `OSMesa`), and Windows (`WGL`) release of **Ashen Engine X** (`ashen-core 0.2.8`), adding Khronos glTF 2.0 `KHR_materials_diffuse_transmission` translucent subsurface scattering across all **14 glTF 2.0 extensions** while preserving the strict **16-sampler (`0..15`, `GL_MAX_TEXTURE_IMAGE_UNITS == 16`)** OpenGL Core hardware ceiling, plus the 4K ProRes 422 Subsurface Jade, Botanical Shoji & Beeswax showcase (`examples/diffuse_transmission_4k_prores.py`) and upgraded raw-raster + NVENC/ProRes GPU benchmark suite (`examples/benchmark_gpu_nvenc.py`).

### Highlights
- **glTF 2.0 `KHR_materials_diffuse_transmission` Subsurface Scattering (`Material.diffuse_transmission*`, `load_glb()`, `surface.frag`)**:
  - Parses and fail-closed validates `diffuseTransmissionFactor` (`[0, 1]`), linear `diffuseTransmissionColorFactor` (`[0, 1]^3` or `#rrggbb`), `.a`-channel linear `diffuseTransmissionTexture`, and `.rgb`-channel sRGB `diffuseTransmissionColorTexture` (with independent `TEXCOORD_0`/`TEXCOORD_1` and `KHR_texture_transform`), registering `"KHR_materials_diffuse_transmission"` in `SUPPORTED_GLTF_EXTENSIONS` (`14` total extensions).
  - Enforces front-side Lambertian energy conservation `(1 - diffuseTransmission)` on non-metallic dielectrics while evaluating opposite-hemisphere (`-N`) diffuse BTDF backlighting across sun (with thickness-offset entry-surface shadow visibility), fill, `KHR_lights_punctual` directional/point/spot lights, and `-N` HDR equirectangular / studio IBL irradiance—coupled with `KHR_materials_volume` Beer-Lambert slab absorption (`thickness > 0`) vs. thin-walled translucency (`thickness == 0`), sheen exit scaling, clearcoat attenuation, and `KHR_materials_unlit` exclusion.
- **Zero-Loss 16-Sampler (`0..15`) Channel Packing (`get_packed_channels_texture`)**:
  - Packs `diffuseTransmissionColorTexture.rgb` across the free `.b` channels of units `9` (`clearcoat_map.b`), `10` (`iridescence_map.b`), and `12` (`transmission_map.b`) and `diffuseTransmissionTexture.a` into `12` (`transmission_map.a`), keeping fragment samplers strictly at **`16/16` (`0..15`)** with `19` independent UV transform slots (`uv_mat[19]`).
- **Upgraded Cross-GPU Raw PBR Raster + 4K/8K NVENC & ProRes Benchmark Suite (`examples/benchmark_gpu_nvenc.py`)**:
  - Isolates pure GPU PBR rasterization (`raw_rgb8` FPS, `ms/frame`, `MP/s`), probes live hardware `h264_nvenc`/`hevc_nvenc`/`av1_nvenc` device usability, benchmarks the full 14-extension `v0.2.8` PBR workload (`--scene full14`), and emits JSON + Markdown scorecards.
- **Verification**:
  - **82/82 passing tests** verified on both live **NVIDIA Tesla T4 hardware `EGL`** (`OpenGL 3.3.0 NVIDIA 595.112.07`) and headless Linux `EGL` (`73` unit/PBR/loader/red-team tests, `3` ordered-pass tests, `6` manifest integrity tests), with all 7/7 `scripts/verify_release.sh` stages passing.

### Live Cross-GPU Throughput Matrix (`v0.2.8` `--scene full14`, Driver `595.112.07`, `2048` Shadow, `16/16` Samplers)

| GPU Tier (`EGL` / Driver `595.112.07`) | `1080p` Raw / H.264 / HEVC / ProRes | `4K UHD` Raw (`MP/s`) / H.264 / HEVC / ProRes | `8K UHD` Raw (`MP/s`) / HEVC (`full14` / HDR) |
| :--- | :--- | :--- | :--- |
| **NVIDIA RTX PRO 6000 Blackwell** (`96 GiB`) | `70.76` / `49.38` / `48.64` / `46.80 fps` | `60.45 fps` (`501.39`) / `34.74` / `34.46` / `25.79 fps` | `10.70 fps` (`354.84`) / `4.67` (`7.11 fps` HDR) |
| **NVIDIA L4** (`24 GiB`) | `26.88` / `19.06` / `19.11` / `16.06 fps` | `16.10 fps` (`133.52`) / `11.63` / `11.52` / `7.62 fps` | `3.27 fps` (`108.63`) / `1.68` (`2.75 fps` HDR) |
| **NVIDIA Tesla T4** (`16 GiB`, `82/82` tests) | `22.52` / `17.92` / `17.71` / `16.46 fps` | `16.11 fps` (`133.66`) / `10.77` / `10.91` / `6.08 fps` | `3.26 fps` (`108.15`) / `1.66` (`2.99 fps` HDR) |
| **Mesa `llvmpipe`** (CPU `EGL` fallback) | `0.30` / `0.29` / `0.25` / `0.29 fps` | `0.08 fps` (`0.68`) / `0.08` / `0.08` / `0.08 fps` | — |

### Release Artifact SHA-256 Digests (`v0.2.8`)
- `Ashen Core/SOURCE.sha256` (`97` verified source files): `639996110b3b6abd9cfbc1db57b34aa0695648ec02316efe47c6ae69489a09c0`
- `Ashen-Core-X-0.2.8.zip` (`2,785,927` B): `58183e5d44446df844acbe7794948d25b67f1fcb030a702b00ec7d07c4e620a5`
- `ashen_core-0.2.8-py3-none-any.whl` (`1,412,638` B): `26fc8fd6aacfeaeeda15a1ab5f7692b1adefc41328d6277cf24498f31d70dbc4`
- `ashen_core-0.2.8.tar.gz` (`2,768,828` B): `18932066ad5b7cd4e34717e7615130552b92638d26ce2b38e7b7353907de7b20`
- `SHA256SUMS.txt` (`279` B): `9004804c1b5a38393423b2500b24a881db15c0042f45e37290e8a081fd0c20ca`

## v0.2.7 (2026-12-25)

Universal cross-platform Apple Silicon / Intel macOS (`darwin` `CGL` OpenGL 4.1 Core, CPython `3.10`–`3.15+`), headless Linux (`EGL` / `X11` / `OSMesa`), and Windows (`WGL`) release of **Ashen Engine X** (`ashen-core 0.2.7`), adding ratified Khronos glTF 2.0 `KHR_materials_anisotropy` (asymmetric brushed-metal GGX NDF, height-correlated Smith visibility, and bent-normal IBL), `KHR_materials_dispersion` (Abbe-number Fraunhofer RGB chromatic prism glass refraction with per-wavelength Beer-Lambert absorption), Khronos ORM sampler packing preserving the strict 16-sampler OpenGL Core hardware ceiling (`0..15`), and the 4K ProRes 422 Brushed Anisotropy & Chromatic Dispersion showcase (`examples/anisotropy_dispersion_4k_prores.py`).

### Highlights
- **glTF 2.0 `KHR_materials_anisotropy` Brushed Metal Shading (`Material.anisotropy*`, `load_glb()`, `surface.frag`)**:
  - Parses and fail-closed validates `anisotropyStrength` (`[0, 1]`), `anisotropyRotation` (counter-clockwise radians in tangent-bitangent space), and linear RGB `anisotropyTexture` (`.rg` direction in `[-1, 1]`, `.b` strength in `[0, 1]`, independent `TEXCOORD_0`/`TEXCOORD_1` and `KHR_texture_transform`), registering `"KHR_materials_anisotropy"` in `SUPPORTED_GLTF_EXTENSIONS`.
  - Evaluates ratified Khronos `D_GGX_anisotropic` and height-correlated `V_GGX_anisotropic` (`alpha_t = mix(alpha, 1.0, strength^2)`, `alpha_b = alpha`) across sun, fill, and `KHR_lights_punctual` directional/point/spot lights plus bent-normal reflection vectors across HDR equirectangular and procedural studio IBL, with MikkTSpace `TANGENT`, screen-space cotangent, and azimuthal geometric tangent fallbacks.
- **glTF 2.0 `KHR_materials_dispersion` Abbe Chromatic Prism Glass (`Material.dispersion`, `Material.dispersive_iors()`, `load_glb()`, `surface.frag`)**:
  - Parses and fail-closed validates `dispersion` (`20 / V_d >= 0.0`), computes Fraunhofer RGB indices of refraction `iors = max((ior - halfSpread, ior, ior + halfSpread), 1.0)` with `halfSpread = (ior - 1.0) * 0.025 * dispersion`, and traces per-wavelength Snell refraction across `scene_grab_map`, HDR `env_map`, studio IBL, and per-channel `KHR_materials_volume` Beer-Lambert slab absorption.
- **16-Sampler OpenGL Core Ceiling (`0..15`) via Khronos ORM Packing**:
  - Packs `(occlusionTexture.r, metallicRoughnessTexture.g, metallicRoughnessTexture.b)` onto unit `4` (`get_packed_orm_texture`, zero-copy for shared glTF ORM textures) so `anisotropy_map` occupies dedicated RGB8 unit `7` while keeping total fragment samplers strictly at **`16` (`0..15`)** (`GL_MAX_TEXTURE_IMAGE_UNITS == 16` on Apple macOS OpenGL 4.1 Core) with `17` independent per-slot UV transforms (`uv_mat[17]`).
- **Verification**:
  - **78/78 passing tests** (`69` unit/PBR/loader/red-team tests, `3` ordered-pass tests, `6` manifest integrity tests) and all 7/7 `scripts/verify_release.sh` stages passing.
### Release Artifact SHA-256 Digests (`v0.2.7`)
- `Ashen Core/SOURCE.sha256` (`97` verified source files): `0d8f4cb9685e3c46dfd5f34d5036bd7cecf8e22a94c7692ff8902764946106b6`
- `Ashen-Core-X-0.2.7.zip` (`2,780,589` B): `c6ce2f63afa66b32373ae8f207254a8b15623a975db1adfd2036921efc74a826`
- `ashen_core-0.2.7-py3-none-any.whl` (`1,410,330` B): `e538335ce434ffed4cd776fb84d2b454cee82285de2605471a915c2686e9f0b2`
- `ashen_core-0.2.7.tar.gz` (`2,763,406` B): `d819e46e0a8f322df3a2d8472a5a71118b9a070baae7281b4eb9611ab6ac4346`
- `SHA256SUMS.txt` (`279` B): `8ab84821b33bbad8fa5f47da607fdc20a365a9a117eee8b9b502f5567ae0de7c`

## v0.2.6 (2026-12-25)

Universal cross-platform Apple Silicon / Intel macOS (`darwin` `CGL` OpenGL 4.1 Core, CPython `3.10`–`3.15+`), headless Linux (`EGL` / `X11` / `OSMesa`), and Windows (`WGL`) release of **Ashen Engine X** (`ashen-core 0.2.6`), adding ratified Khronos glTF 2.0 `KHR_materials_volume` (Beer-Lambert volumetric glass absorption), `KHR_materials_iridescence` (Belcour & Barla thin-film Airy interference), `KHR_materials_unlit`, and the 4K ProRes 422 Velvet, Volume Crystal, Iridescence & Clearcoat Metal showcase (`examples/velvet_volume_iridescence_4k_prores.py`) within OpenGL 3.3 / 4.1 Core's 16-sampler hardware ceiling.

### Highlights
- **glTF 2.0 `KHR_materials_volume` Beer-Lambert Volumetric Absorption (`Material.thickness*`, `Material.attenuation_*`, `load_glb()`, `surface.frag`)**:
  - Parses and fail-closed validates `thicknessFactor` (`>= 0`), linear `.g`-channel `thicknessTexture` (with independent `TEXCOORD_0`/`TEXCOORD_1` and `KHR_texture_transform`), positive `attenuationDistance`, and linear `attenuationColor` (`[0, 1]^3`), scaling `thicknessFactor` automatically across node and instance transforms and registering `"KHR_materials_volume"` in `SUPPORTED_GLTF_EXTENSIONS`.
  - Computes internal Snell-refracted slab path length `d_path = thickness / max(cos(theta_t), 0.2)`, thickness-proportional `scene_grab_map` screen-space refraction offset, and Beer-Lambert transmittance `exp(-sigma_t * d_path)` where `sigma_t = -ln(attenuationColor) / attenuationDistance`.
- **glTF 2.0 `KHR_materials_iridescence` & `KHR_materials_unlit` (`Material.iridescence*`, `Material.unlit`, `load_glb()`, `surface.frag`)**:
  - Implements Belcour & Barla (2017) / Khronos spectral thin-film Airy interference (`iridescenceFactor` `[0, 1]`, `iridescenceIor >= 1.0`, `iridescenceThicknessMinimum`/`Maximum` in nm, `.r`-channel `iridescenceTexture`, and `.g`-channel `iridescenceThicknessTexture`) across direct sun/fill lights, `KHR_lights_punctual` lights, and HDR/studio IBL with `1 - max(F)` energy conservation.
  - Implements ratified `KHR_materials_unlit` (`Material.unlit = True`), outputting exact sRGB `baseColor` independent of scene lighting while honoring `OPAQUE` / `MASK` / `BLEND` alpha modes.
- **16-Sampler Hardware Ceiling & Universal macOS (`darwin` Apple Silicon M-series `CGL`) + Linux + Windows Portability**:
  - Packs `(clearcoatTexture.r, clearcoatRoughnessTexture.g)` on unit `9`, `(iridescenceTexture.r, iridescenceThicknessTexture.g)` on unit `10`, and `(transmissionTexture.r, thicknessTexture.g)` on unit `12` alongside RGBA sheen (`14`) and specular (`15`), keeping total fragment samplers strictly at `16` (`0..15`) (`GL_MAX_TEXTURE_IMAGE_UNITS == 16` on Apple macOS OpenGL 4.1 Core) with 16 independent per-slot UV transforms (`uv_mat[16]`).
  - Adds first-class 64-bit macOS (`darwin` `arm64`/`x86_64`, CPython `3.10`–`3.15+`) support in `Renderer` (`cgl` auto-selection), `first_shot.py`, `safe_setup.py`, `cli.py` (CPython 3.15 `argparse` help-format compatibility), and `scripts/verify_release.sh`.
- **4K UHD Velvet, Beer-Lambert Volume Crystal, Thin-Film Iridescence & Clearcoat Metal Showcase (`examples/velvet_volume_iridescence_4k_prores.py`)**:
  - Self-contained HDR studio + 11-extension binary `.glb` showcase rendering 4K UHD (`3840x2160`) 10-bit 4:2:2 Apple ProRes 422 `.mov` and BT.709 H.264 `.mp4`.
- **Verification & Cross-Platform Hardware Proof**:
  - **74/74 passing tests** (`65` unit/PBR/loader/red-team tests, `3` ordered-pass tests, `6` manifest integrity tests) verified end-to-end on both **Apple Silicon M6 macOS (`darwin` `arm64`, `OpenGL 4.1 APPLE-23.1.1`, Python `3.15.0`)** and **Linux NVIDIA Tesla T4 GPU (`EGL`, `OpenGL 3.3.0 NVIDIA 595.112.07`, Python `3.13.5`)**.

### Verified Integrity Digests (`v0.2.6`)

- `Ashen Core/SOURCE.sha256`: `066871c4b83228441ccae1fa3257ccfdaefda309374c9ee0cc5604826df2ec37` (`97` verified source files)
- `Ashen-Core-X-0.2.6.zip`: `90e0086ba13dea8f2d446191541ddcf7ce300225fd55b76b1aa94472422e28b8`
- `ashen_core-0.2.6-py3-none-any.whl`: `7c668ae336fd86f972cdd16062008974664fbeb365d5e4adc232d8822e2d6f69`
- `ashen_core-0.2.6.tar.gz`: `8fd4fb21345688a02059fd1454d0c7ba0ab1b5e3228403d14fac52a0e0c338a1`

## v0.2.5 (2026-12-25)

Cross-platform headless Linux OpenGL 3.3 Core (`EGL` / `X11` / `OSMesa`) and Windows `WGL` release of **Ashen Engine X** (`ashen-core 0.2.5`), adding full Khronos glTF 2.0 `KHR_materials_sheen` (Charlie microfiber cloth BRDF) and `KHR_materials_specular` (dielectric `F0`/`F90` reflectance scaling, tinting, and anti-reflective coating masks) within OpenGL 3.3 Core's 16-sampler hardware budget.

### Highlights
- **glTF 2.0 `KHR_materials_sheen` Microfiber Cloth & Velvet Shading (`Material.sheen_*`, `load_glb()`, `surface.frag`)**:
  - Parses and fail-closed validates `sheenColorFactor` (`[0, 1]^3`), `sheenRoughnessFactor` (`[0, 1]`), sRGB `.rgb` `sheenColorTexture`, and linear `.a` `sheenRoughnessTexture` (each with independent `TEXCOORD_0`/`TEXCOORD_1` and `KHR_texture_transform`), and registers `"KHR_materials_sheen"` in `SUPPORTED_GLTF_EXTENSIONS`.
  - Evaluates Estevez & Kulla (2017) Charlie microfiber normal distribution, Ashikhmin/Neubelt cloth visibility, and directional-albedo substrate energy scaling across direct lights, `KHR_lights_punctual` directional/point/spot lights, HDR/studio IBL, and `clearcoat` topcoat layering.
- **glTF 2.0 `KHR_materials_specular` Dielectric `F0`/`F90` Scaling & Color Tinting (`Material.specular*`, `load_glb()`, `surface.frag`)**:
  - Parses and fail-closed validates `specularFactor` (`[0, 1]`), nonnegative HDR `specularColorFactor` (`>= 0`), linear `.a` `specularTexture`, and sRGB `.rgb` `specularColorTexture` (each with independent `TEXCOORD_0`/`TEXCOORD_1` and `KHR_texture_transform`), and registers `"KHR_materials_specular"` in `SUPPORTED_GLTF_EXTENSIONS`.
  - Modulates dielectric `F0 = min(((ior - 1)/(ior + 1))^2 * specularColor, 1.0) * specularFactor` and grazing `F90 = specularFactor` with `1.0 - max(F.r, max(F.g, F.b))` energy conservation across diffuse, clearcoat, and `KHR_materials_transmission` anti-reflective glass, packing RGBA sampler pairs on texture units `14` and `15` (`16` total samplers `0..15`).
- **Verification & Security Hardening**:
  - **69/69 passing tests** (`60` unit/PBR/loader/red-team tests, `3` ordered-pass tests, `6` manifest integrity tests) verified on hardware NVIDIA Tesla T4 (`EGL`, driver `595.112.07`).

### Verified Integrity Digests (`v0.2.5`)

- `Ashen Core/SOURCE.sha256`: `adab04da30796a2e24e71f9bb23701ec9004329b5deb28276251180084fcacfb` (`97` verified source files)
- `Ashen-Core-X-0.2.5.zip`: `e79aa00f02610ab13941b2adedab236c3da16c7778ce789da19b475d5e8b3430`
- `ashen_core-0.2.5-py3-none-any.whl`: `37fee13eaa553f86f33679f5e5067f8d9888a731e86386ae8239c93bf8e300d7`
- `ashen_core-0.2.5.tar.gz`: `eebb30e77127b17b3aa52fc4f7bd6a51e5e81bed56da6b0d66799883a7458888`

## v0.2.4 (2026-12-25)

Cross-platform headless Linux OpenGL 3.3 Core (`EGL` / `X11` / `OSMesa`) and Windows `WGL` release of **Ashen Engine X** (`ashen-core 0.2.4`), adding Khronos glTF 2.0 `TANGENT` (`VEC4`) MikkTSpace normal mapping, `KHR_materials_ior`, `KHR_materials_transmission` screen-space & HDR IBL dielectric glass refraction, and the 4K HDR clearcoat + transmission ProRes 422 showcase script (`examples/hdr_clearcoat_4k_prores.py`).

### Highlights
- **glTF 2.0 `TANGENT` (`VEC4`) MikkTSpace Normal Mapping (`Mesh.tangents`, `Mesh.compute_tangents`)**:
  - Parses `TANGENT` (`VEC4` `FLOAT` `(tx, ty, tz, w)`) in `load_glb()`, transforms tangent vectors through node and instance linear matrices while flipping handedness `w` under negative-determinant mirrored scales (`det < 0`), and provides `Mesh.compute_tangents()` for procedural/OBJ meshes with `TEXCOORD_0` UVs.
  - Orthonormalizes per-fragment MikkTSpace TBN frames (`B = cross(N, T) * w`) with exact inverse 2×2 `KHR_texture_transform` rotation on both `normalTexture` and `clearcoatNormalTexture`, falling back seamlessly to screen-space cotangent frames when vertex tangents are omitted or `TEXCOORD_1` is selected.
- **glTF 2.0 `KHR_materials_ior` & `KHR_materials_transmission` Dielectric Glass (`Material.ior`, `Material.transmission`, `Material.transmission_texture`)**:
  - Implements ratified Khronos `KHR_materials_ior` (`ior >= 1.0` with `F0 = ((ior - 1)/(ior + 1))^2`, default `1.5` -> `0.04`, plus `ior == 0.0` infinite-IOR `F = 1.0` compatibility mode) and `KHR_materials_transmission` (`transmissionFactor` in `[0, 1]`, `.r`-channel `transmissionTexture` with `KHR_texture_transform` and `TEXCOORD_0`/`TEXCOORD_1` routing), adding both extensions to `SUPPORTED_GLTF_EXTENSIONS`.
  - Resolves the MSAA/single-sample opaque pass + skybox into a mipmapped `scene_grab_map` texture before back-to-front transparent/transmissive draws, projecting 3D Snell's-law refracted rays (`refract(-V, N, 1.0 / ior)`) through `camera_matrix` with roughness-driven mip LOD blur and closed-form inverse-ACES linear recovery so transmissive glass refracts 3D objects behind it with full Fresnel `(1 - F)` energy conservation.
- **4K HDR Clearcoat, Transmission & Punctual-Light ProRes 422 Showcase (`examples/hdr_clearcoat_4k_prores.py`)**:
  - Procedural Radiance HDR studio + embedded glTF 2.0 `TANGENT`, `KHR_materials_clearcoat`, `KHR_materials_ior`, `KHR_materials_transmission`, and `KHR_lights_punctual` showcase rendering direct zero-PNG 10-bit 4:2:2 Apple ProRes 422 `.mov` and BT.709 H.264 `.mp4` at 4K UHD (`3840×2160`).
- **Verification & Security Hardening**:
  - **66/66 passing tests** (`57` unit/PBR/loader/red-team tests, `3` ordered-pass tests, `6` manifest integrity tests) verified via `scripts/verify_release.sh`.

## v0.2.3 (2026-12-25)

Cross-platform headless Linux OpenGL 3.3 Core (`EGL` / `X11` / `OSMesa`) and Windows `WGL` release of **Ashen Engine X** (`ashen-core 0.2.3`), adding full Khronos glTF 2.0 `KHR_lights_punctual` directional, point, and spot lighting across `Scene`, `load_glb()`, and `surface.frag`.

### Highlights
- **glTF 2.0 `KHR_lights_punctual` Directional, Point & Spot Lights (`PunctualLight`, `GlbAsset`, `Scene.lights`)**:
  - Parses and validates root `extensions.KHR_lights_punctual.lights` (`directional`, `point`, and `spot` types, linear `color`, `intensity`, positive `range`, and `0 <= innerConeAngle < outerConeAngle <= pi/2`) plus node-level `extensions.KHR_lights_punctual.light` bindings in `load_glb()`, and registers `"KHR_lights_punctual"` in `SUPPORTED_GLTF_EXTENSIONS`.
  - Transforms local `-Z` (`(0, 0, -1)`) light emission axes and positions through node hierarchies, `y_up_to_z_up`, `center`, and `scale`, attaching a `tuple[PunctualLight, ...]` on `GlbAsset.lights` (while preserving `isinstance(parts, list)` compatibility) and supporting `load_glb(..., return_lights=True)` plus automatic `Scene.add_asset(..., include_lights=True)` placement.
  - Evaluates up to `MAX_PUNCTUAL_LIGHTS = 32` punctual lights per scene (`Scene(lights=...)`, `scene.add_light(...)`) in `surface.frag` with Khronos inverse-square + `(1 - (d / range)^4)^2` range windowing and quadratic spot-cone falloff across Cook-Torrance GGX, dual-normal clearcoat, planar reflections, and classic (`pbr=False`) shading.
- **Verification & Security Hardening**:
  - **63/63 passing tests** (`54` unit/PBR/loader/red-team tests, `3` ordered-pass tests, `6` manifest integrity tests) verified via `scripts/verify_release.sh`.

### Verified Integrity Digests (`v0.2.3`)
- `Ashen Core/SOURCE.sha256` (97 entries, `first_shot.py` `EXPECTED`): `2898c00650c0d894e79b0a391d532de4c7f3de254cd4d73018c3a1fe9fe4a298`
- Deterministic `Ashen-Core-X-0.2.3.zip` (99 files): `81cbf9e3908588cc3b4614cfc0318e847df14d8da63d4b2d28337e9c9540c444`
- `ashen_core-0.2.3-py3-none-any.whl`: `55b4edd891971665834033e9799f218dad7821e46373888ebb906307b190bc00`
- `ashen_core-0.2.3.tar.gz`: `fb6cc0c8b567cf6a300d190b723e25496489e02dbfc2ba0736c7c8f06bfc92f9`

## v0.2.2 (2026-12-25)

Cross-platform headless Linux OpenGL 3.3 Core (`EGL` / `X11` / `OSMesa`) and Windows `WGL` release of **Ashen Engine X** (`ashen-core 0.2.2`), adding full Khronos glTF 2.0 `KHR_materials_clearcoat` (dual-normal clearcoat lobe + roughness/factor/normal textures), `KHR_materials_emissive_strength` HDR emission scaling, `extensionsRequired` fail-closed validation, and multi-UV `TEXCOORD_0` + `TEXCOORD_1` support for baked `occlusionTexture` AO lightmaps and alpha-cutout shadows (`#13`).

### Highlights
- **Full glTF 2.0 `KHR_materials_clearcoat` & `KHR_materials_emissive_strength` (`#13`)**:
  - Parses and validates `clearcoatFactor`, `clearcoatRoughnessFactor`, `.r`-channel `clearcoatTexture`, `.g`-channel `clearcoatRoughnessTexture`, and independent `clearcoatNormalTexture` (`scale`, `texCoord` `0|1`, and `KHR_texture_transform`) into `Material` (`clearcoat_roughness`, `clearcoat_texture`, `clearcoat_roughness_texture`, `clearcoat_normal_texture`, `clearcoat_normal_scale`).
  - Dual-normal clearcoat shading in `surface.frag`: decouples clearcoat normal perturbation (`n_coat`) from base-layer normal mapping (`n`) across direct GGX lighting and mipmapped HDR / studio clearcoat IBL.
  - Parses and validates `KHR_materials_emissive_strength` (`emissiveStrength >= 0.0`), scaling linear HDR emission cleanly through ACES filmic tone mapping, and enforces root `extensionsRequired` against `SUPPORTED_GLTF_EXTENSIONS`.
- **Multi-`TEXCOORD_1` UV Sets for glTF AO Lightmaps & Cutout Shadows (`#13`)**:
  - Adds secondary `Mesh.uvs1` (`TEXCOORD_1`, supporting `FLOAT`, normalized `UNSIGNED_BYTE`, and normalized `UNSIGNED_SHORT` `VEC2` accessors) and per-slot `Material.*_uv_set` (`0` or `1`) selectors across all 8 PBR/AO/clearcoat texture slots in `surface.vert` / `surface.frag` plus `MASK` / `BLEND` cutout shadow casting in `depth.frag`.
  - Enables baked non-overlapping `TEXCOORD_1` `occlusionTexture` ambient-occlusion lightmaps alongside tiled `TEXCOORD_0` base/normal/roughness maps (`examples/glb_prores_studio.py`).
- **Verification & Security Hardening (`#13`)**:
  - **60/60 passing tests** (`51` unit/PBR/loader/red-team tests, `3` ordered-pass tests, `6` manifest integrity tests) verified live on NVIDIA L4 (`EGL`, driver `580.82.07`).

### Verified Integrity Digests (`v0.2.2`)
- `Ashen Core/SOURCE.sha256` (97 entries, `first_shot.py` `EXPECTED`): `5b172e02b08c0888a9767db78249e5ce0a0c8b282c6559086f2793f5224d5aab`
- Deterministic `Ashen-Core-X-0.2.2.zip` (99 files): `ac771d3b8f32c8b65e4b779ef217e8d3051fe2614b0e2c8198788e0e7d0ce1f9`
- `ashen_core-0.2.2-py3-none-any.whl` (NVIDIA L4 verification build): `2f103ddede6d6ed02da0a0649017f7f1c2bb0f3aa0c19ac41e5c899d4a93b32f`
- `ashen_core-0.2.2.tar.gz` (NVIDIA L4 verification build): `7cb98451d97db94f7d2c119736d37831d81dd62fb4e61ab3817b54aec78e0b01`

## v0.2.1 (2026-12-25)

Cross-platform headless Linux OpenGL 3.3 Core (`EGL` / `X11` / `OSMesa`) and Windows `WGL` release of **Ashen Engine X** (`ashen-core 0.2.1`), adding zero-dependency Radiance `.hdr` and OpenEXR `.exr` equirectangular environment maps with roughness-prefiltered PBR image-based lighting (IBL), glTF 2.0 `KHR_texture_transform` UV scale/rotation/offset support across all PBR and shadow-cutout passes, and the glTF 2.0 `occlusionTexture` / `alphaMode` + L4 NVENC benchmark suite from `#11`.

### Highlights
- **HDR Equirectangular `.hdr` / `.exr` Environment Maps & PBR IBL (`#12`)**:
  - Zero-dependency Radiance RGBE loader (`load_hdr` for `.hdr` / `.pic`, supporting adaptive scanline RLE and uncompressed scanlines with `EXPOSURE` header scaling) and single-part scanline OpenEXR v2 loader (`load_exr` for `.exr`, supporting `NO`, `RLE`, `ZIPS`, and `ZIP` compression with predictor + byte-interleave reconstruction across `HALF`, `FLOAT`, and `UINT` channels), unified under `load_environment()` and `EnvironmentMap`.
  - Cross-verified against native C++ OpenCV / IlmImf `.exr` and Radiance `.hdr` encoders on Linux (`0.0` max abs error on `FLOAT` ZIP `.exr`, `2.44e-05` max abs error on `HALF` ZIP `.exr`, `9.38e-03` max abs error on 8-bit mantissa RGBE `.hdr`).
  - Mipmapped `GL_RGBA16F` equirectangular upload on texture unit `8` (`GL_REPEAT` horizontal wrap, `GL_CLAMP_TO_EDGE` polar clamp) driving live skybox background rendering in `sky.frag` and roughness-prefiltered diffuse irradiance, Cook-Torrance GGX specular reflections, and clearcoat reflections in `surface.frag`.
  - Scene-level controls via `Scene(env_map=..., env_intensity=1.0, env_rotation=0.0, env_background=True)` and new `--env`, `--env-intensity`, `--env-rotation`, and `--no-env-background` CLI options (plus procedural studio `.hdr` generation) in `examples/glb_prores_studio.py`.
- **glTF 2.0 `KHR_texture_transform` UV Scale, Rotation & Offset (`#12`)**:
  - Full parsing and validation of `extensions.KHR_texture_transform` (`offset`, counter-clockwise `rotation` in radians, `scale`, and `texCoord` validation) across all 5 glTF 2.0 PBR texture slots (`baseColorTexture`, `metallicRoughnessTexture`, `normalTexture`, `occlusionTexture`, `emissiveTexture`) in `load_glb()`, including proper enforcement when listed in `extensionsRequired`.
  - First-class `UVTransform(offset=(0.0, 0.0), rotation=0.0, scale=(1.0, 1.0))` dataclass with material-wide `Material.uv_transform` and per-slot `*_uv_transform` overrides, cotangent normal-map derivative rotation in `surface.frag`, and UV-transformed `MASK` / high-opacity `BLEND` cutout shadow maps in `depth.frag`.
- **glTF 2.0 `occlusionTexture` & `alphaMode` (`OPAQUE` / `MASK` / `BLEND`), ProRes 422 Studio & L4 NVENC Benchmarks (`#11`)**:
  - Ambient occlusion `.r`-channel IBL attenuation (`occlusion_texture`, `occlusion_strength`), alpha-cutout `MASK` fragment discard + shadow casting, and view-dependent back-to-front centroid sorting for translucent `BLEND` surfaces across primary and mirror passes.
  - Zero-PNG textured GLB -> 10-bit Apple ProRes 422 studio pipeline (`examples/glb_prores_studio.py`) and reproducible 1080p / 4K UHD / 8K UHD GPU + NVENC benchmark suite (`examples/benchmark_gpu_nvenc.py`).

### Security Hardening & Verification
- **Fail-Closed HDR/EXR & glTF Extension Validation (`#12`)**: Bounded dimension/pixel caps (`<= 8192` per axis, `<= 33,554,432` pixels), non-finite/negative float sanitization, OpenEXR tiled/deep/multi-part rejection and zlib decompression caps, strict finite validation on `UVTransform` fields, and **56/56 passing tests** (`47` unit/PBR/loader/red-team tests, `3` ordered-pass tests, `6` manifest integrity tests) verified live on NVIDIA L4 (`EGL`, driver `580.82.07`).

### Quick Install & Verification
```bash
pip install "git+https://github.com/halthinks/ashen-engineX.git@v0.2.1#subdirectory=Ashen Core"
ashen doctor
```

To build and verify deterministic local release distributions (`Ashen-Core-X-0.2.1.zip`, wheel, sdist, and `SHA256SUMS.txt`):
```bash
git clone https://github.com/halthinks/ashen-engineX.git
cd ashen-engineX
bash ./scripts/verify_release.sh ./dist
```

### Verified Integrity Digests (`v0.2.1`)
- `Ashen Core/SOURCE.sha256` (97 entries, `first_shot.py` `EXPECTED`): `f6aef2ffa946513c81dab8bd8b2faa7ee5e51df52b94bcd2abc94fe4869ac976`
- Deterministic `Ashen-Core-X-0.2.1.zip` (99 files): `c26f6eb22f23fd7f496b548a3a56a59f40b2800ae362b8b0c977a10e33dfee15`
- `ashen_core-0.2.1-py3-none-any.whl` (NVIDIA L4 verification build): `1effd2dbade91080d350021b0f8164471c32807879d5872604ffcc122186eb79`
- `ashen_core-0.2.1.tar.gz` (NVIDIA L4 verification build): `595edf15cf3cc6013a6a14827d23482056af5728c2e846f91564e6021af41904`

## v0.2.0 (2026-12-24)

Initial public release of **Ashen Engine X** (`ashen-core 0.2.0`): headless Linux OpenGL 3.3 Core (`EGL` / `X11` / `OSMesa`) + Windows `WGL`, Cook-Torrance GGX PBR + embedded glTF 2.0 textures, zero-PNG `render_video()` streaming, BT.709 H.264 / HEVC (`hvc1`) / NVENC / 10-bit ProRes 422 export, PEP 639 SPDX packaging, and 5-track parser/shader hardening (`#1`–`#10`).
