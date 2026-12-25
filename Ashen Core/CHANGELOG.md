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
