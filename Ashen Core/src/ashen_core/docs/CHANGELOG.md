# Changelog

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

## v0.2.8 (2026-12-25)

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
  - **82/82 passing tests** (`73` unit/PBR/loader/red-team tests, `3` ordered-pass tests, `6` manifest integrity tests) and all 7/7 `scripts/verify_release.sh` stages passing.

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

# Ashen Core 0.2.5 (ashen-engineX)

glTF 2.0 `KHR_materials_sheen` (Charlie microfiber cloth BRDF) and `KHR_materials_specular` (dielectric F0/F90 tinting and anti-reflective masking) release built on Ashen Core 0.2.4:

- **glTF 2.0 `KHR_materials_sheen` Microfiber Cloth Shading (`Material.sheen_color`, `Material.sheen_roughness`, `sheen_color_texture`, `sheen_roughness_texture`)**: Parses `sheenColorFactor`, `sheenRoughnessFactor`, sRGB `.rgb` `sheenColorTexture`, and linear `.a` `sheenRoughnessTexture` (with independent `TEXCOORD_0`/`TEXCOORD_1` and `KHR_texture_transform`) in `load_glb()`, and evaluates Estevez & Kulla (2017) Charlie microfiber normal distribution, Ashikhmin/Neubelt cloth visibility, and directional-albedo energy-conserving substrate scaling across direct lights, `KHR_lights_punctual`, HDR/studio IBL, and `clearcoat` topcoat layering.
- **glTF 2.0 `KHR_materials_specular` Dielectric Specular Scaling & Tinting (`Material.specular`, `Material.specular_color`, `specular_texture`, `specular_color_texture`)**: Parses `specularFactor` (`[0, 1]`), nonnegative HDR `specularColorFactor`, linear `.a` `specularTexture`, and sRGB `.rgb` `specularColorTexture` (with independent `TEXCOORD_0`/`TEXCOORD_1` and `KHR_texture_transform`), modulating dielectric `F0 = min(((ior - 1)/(ior + 1))^2 * specularColor, 1.0) * specularFactor` and grazing `F90 = specularFactor` while packing RGBA sampler pairs to stay strictly within OpenGL 3.3 Core's 16-sampler hardware limit (`0..15`).

# Ashen Core 0.2.4 (ashen-engineX)

glTF 2.0 `TANGENT` (`VEC4`) MikkTSpace normal mapping, `KHR_materials_ior`, and `KHR_materials_transmission` dielectric glass refraction release built on Ashen Core 0.2.3:

- **glTF 2.0 `TANGENT` (`VEC4`) Attribute & MikkTSpace Normal Mapping (`Mesh.tangents`, `Mesh.compute_tangents`, `surface.vert`, `surface.frag`)**: Parses `TANGENT` (`VEC4` `FLOAT` `(tx, ty, tz, w)`) in `load_glb()`, preserves handedness `w` across negative-determinant mirrored node/instance transforms, orthonormalizes MikkTSpace TBN frames with inverse `KHR_texture_transform` 2×2 UV rotation on both `normalTexture` and `clearcoatNormalTexture` (with automatic screen-space cotangent fallback when `TANGENT` is absent or `TEXCOORD_1` is selected), and adds `Mesh.compute_tangents()` smooth-welded UV tangent generation.
- **glTF 2.0 `KHR_materials_ior` & `KHR_materials_transmission` Dielectric Glass Shading (`Material.ior`, `Material.transmission`, `Material.transmission_texture`)**: Ratified Khronos `ior` validation (`ior >= 1.0` with `F0 = ((ior - 1)/(ior + 1))^2`, plus `ior == 0.0` infinite-IOR `F = 1.0` compatibility mode), `.r`-channel `transmissionTexture` (`KHR_texture_transform` + `TEXCOORD_0`/`TEXCOORD_1`), energy-conserving `(1 - F) * (1 - metallic) * transmission` BTDF with closed-form inverse-ACES mipmapped opaque-scene refraction grab buffer (`scene_grab_map`) + Snell's-law `camera_matrix` ray deflection + HDR IBL fallback, and `"KHR_materials_ior"` / `"KHR_materials_transmission"` support in `SUPPORTED_GLTF_EXTENSIONS`.

# Ashen Core 0.2.3 (ashen-engineX)

glTF 2.0 punctual directional, point, and spot lighting release built on Ashen Core 0.2.2:

- **glTF 2.0 `KHR_lights_punctual` (`PunctualLight`, `Scene.lights`, `Scene.add_light`, `GlbAsset.lights`)**: Full Khronos-compliant parsing, node-hierarchy / `y_up_to_z_up` / `center` / `scale` world transformation, and `Scene.add_asset(..., include_lights=True)` placement of `directional`, `point`, and `spot` lights (up to `MAX_PUNCTUAL_LIGHTS = 32` per scene) with physical inverse-square + `(1 - (d/range)^4)^2` range windowing and smooth quadratic inner/outer cone attenuation across Cook-Torrance GGX, dual-normal clearcoat, and classic shading in `surface.frag`.

# Ashen Core 0.2.2 (ashen-engineX)

glTF 2.0 dual-normal clearcoat, HDR emissive strength, and multi-UV (`TEXCOORD_1`) lightmap release built on Ashen Core 0.2.1:

- **Full glTF 2.0 `KHR_materials_clearcoat` & `KHR_materials_emissive_strength`**: Dual-normal clearcoat shading (`clearcoatFactor`, `clearcoatRoughnessFactor`, `.r`-channel `clearcoatTexture`, `.g`-channel `clearcoatRoughnessTexture`, independent `clearcoatNormalTexture` + `scale`), unbounded HDR `emissiveStrength` scaling, and fail-closed `extensionsRequired` validation (`SUPPORTED_GLTF_EXTENSIONS`).
- **Multi-UV `TEXCOORD_0` + `TEXCOORD_1` Lightmap & Cutout Support (`Mesh.uvs1`, `Material.*_uv_set`)**: Full `TEXCOORD_1` (`FLOAT`, normalized `UNSIGNED_BYTE`, and normalized `UNSIGNED_SHORT`) parsing in `load_glb()` and per-slot `0|1` UV set routing across all eight PBR/AO/clearcoat samplers in `surface.frag` plus `MASK`/`BLEND` cutout shadow maps in `depth.frag` (enabling baked non-overlapping `TEXCOORD_1` `occlusionTexture` AO lightmaps alongside tiled `TEXCOORD_0` base/normal maps).

# Ashen Core 0.2.1 (ashen-engineX)

HDR image-based lighting, glTF 2.0 texture transforms, alpha/AO, and GPU benchmark release built on Ashen Core 0.2.0:

- **HDR Equirectangular `.hdr` / `.exr` Environment Maps (`EnvironmentMap`, `load_hdr`, `load_exr`, `load_environment`)**: Zero-dependency Radiance RGBE (`.hdr` / `.pic`, adaptive RLE & uncompressed) and single-part scanline OpenEXR v2 (`.exr`, `NO`/`RLE`/`ZIPS`/`ZIP` compression with `HALF`, `FLOAT`, and `UINT` channels) loaders feeding mipmapped `GL_RGBA16F` equirectangular skybox rendering (`sky.frag`) and roughness-prefiltered PBR diffuse irradiance, specular GGX, and clearcoat IBL (`surface.frag`) via `Scene(env_map=..., env_intensity=1.0, env_rotation=0.0, env_background=True)`.
- **glTF 2.0 `KHR_texture_transform` (`UVTransform`)**: Full `offset`, counter-clockwise `rotation` (in radians), `scale`, and `texCoord` override parsing and validation across all five PBR texture slots (`baseColorTexture`, `metallicRoughnessTexture`, `normalTexture`, `occlusionTexture`, `emissiveTexture`), cotangent-frame derivative rotation in `surface.frag`, and transformed `MASK` cutout shadow casting in `depth.frag`.
- **glTF 2.0 `occlusionTexture` & `alphaMode` (`OPAQUE` / `MASK` / `BLEND`), Studio ProRes Script & 4K/8K L4 Benchmarks (`#11`)**: `.r`-channel ambient/IBL occlusion attenuation (`occlusion_strength`), alpha-tested `MASK` discard + cutout shadows, view-dependent back-to-front sorted `BLEND` transparency, `examples/glb_prores_studio.py`, and `examples/benchmark_gpu_nvenc.py` live 1080p/4K/8K NVIDIA L4 EGL + NVENC + 10-bit ProRes 422 benchmarks.

# Ashen Core 0.2.0 (ashen-engineX)

General-purpose cross-platform and PBR release built on Ashen Core 0.1.0rc6:

- **Headless Linux & Python 3.10+ Support**: Automatic OpenGL 3.3 `egl` -> `x11` -> `osmesa` backend selection (including `glcontext`-compatible `ASHEN_GL_BACKEND=x11` / `--backend x11`), multi-GPU `--device-index` / `ASHEN_GL_DEVICE_INDEX` support, `ashen doctor` NVIDIA-vs-`llvmpipe` diagnostic hints, and Colab/container NVIDIA EGL ICD auto-registration (`scripts/setup_linux.sh`).
- **Cook-Torrance GGX PBR Pipeline, Camera Roll & Motion Blur**: Optional `Scene(pbr=True, exposure=..., fill_color=..., fill_power=...)` mode with GGX microfacet specular, Smith-Schlick masking, `Material(clearcoat=..., emissive=..., emissive_strength=...)`, studio softbox IBL, procedural grain micro-normals, ACES filmic tone mapping (`pbr=False` preserves full 0.1.0rc6 backward compatibility), `Camera(..., roll=...)` banking, and linear-light temporal motion blur (`render_sequence(..., subframes=1..128, shutter=...)` / `ashen sequence --subframes`).
- **Native 3D Mesh & Embedded glTF Texture Loaders**: `load_obj` (with `vt`/`vn`), `load_stl` (binary & ASCII), and `load_glb` (binary glTF 2.0 with node hierarchy transforms, `TEXCOORD_0` UVs, embedded `baseColorTexture` / `metallicRoughnessTexture` / `normalTexture` / `emissiveTexture`, tangent-free cotangent normal mapping, and `KHR_materials_clearcoat`) plus `TextureMap` and `Scene.add_asset()`.
- **Zero-PNG Streaming & BT.709 / FFmpeg 8 Multi-Codec Export**: `render_video(..., codec=...)` (`ashen stream`, `ashen sequence --no-pngs`), `encode_mp4(..., codec=...)`, `ashen sequence --mp4 --codec`, `ashen encode --codec`, `examples/pbr_studio_demo.py`, and `examples/nvenc_8k_stream.py` supporting `h264` (`libx264`), `h264_nvenc`, `hevc` (`libx265` `hvc1`), `hevc_nvenc` (`hvc1`), and 10-bit 4:2:2 `prores` (`prores_ks` `yuv422p10le` `.mov`) with Rec.709 (`bt709`) color-matrix conversion and frame-level `setparams` tagging across FFmpeg 5–8.

# Ashen Core 0.1.0rc6

Core works alone or with Ashen Bridge 0.1.0rc6. This edition checks Python, the bootstrap and the new project's pip before downloads. It verifies the locked local packages and the installed versions. The pip lock is 26.3.1. Rendering dependencies are unchanged.

The original copper sunset and full Bridge flight play individually at native size. The visitor directs any changes. The setup checks, twelve renderer tests, five launcher tests and three ordered-pass tests remain. No changes to the renderer, shaders, art, camera, lighting or sampling.
