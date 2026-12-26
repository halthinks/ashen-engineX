# Scene reference

For the first run use [START_HERE.md](START_HERE.md). For the guided changes see [the pairs](PICTURES.md). Every example below uses the new working folder and its installed Python.

## Four built-in scenes

Use unused file names. The low-level still command replaces an existing destination. The sequence command refuses overlapping frame names.

```powershell
$py = (Resolve-Path ".\env\Scripts\python.exe").Path
& $py -I -B -m ashen_core render colonnade --output columns.png
& $py -I -B -m ashen_core render courtyard --output vessels.png
& $py -I -B -m ashen_core render mobile --time 2 --output mobile.png
& $py -I -B -m ashen_core render meridian --time 2.5 --output house.png
& $py -I -B -m ashen_core render meridian --time 2.5 --light east --output east.png
& $py -I -B -m ashen_core render meridian --view alternate --output across.png
& $py -I -B -m ashen_core sequence mobile --frames 24 --fps 24 --width 640 --height 360 --output "Mobile frames"
```

For columns try changing the angle. For the pots look at the different highlights. The mobile turns with time. For Meridian, follow one shadow as the light switches. The CLI writes individual files directly. The local gallery collects completed takes from `shot.py` and `scene.py`.

## Build your first object

In the working `scene.py`, replace the contents of `build(t)` with this short body, keeping the existing imports and function header. Preserve the earlier script. Render with `& $py -I -B .\scene.py "One drum"`. Try raising just the last number in the camera’s eye from 2 to 4. Compare against the first drum.

```python
    world = Scene(sun=Sun((-1, -.4, .7)))
    world.add(box(12, 12, .2), Material("#448380"), (0, 0, -.2))
    world.add(cylinder(1, 1.25), Material("#bc552c", grain=.55))
    world.add(cylinder(1.04, .09), Material("#efb049", .25, .7), (0, 0, 1.25))
    return world, Camera.look_at((3, -5, 2), (0, 0, .7), 36)
```

The ground ends at zero. The drum starts there. Its gold lid begins where the drum stops. For motion, move the eye with `t` in seconds, for example `(3-t, -5, 2)`. A still scene with a fixed camera cannot make 96 distinct frames.

To see the supplied examples, inspect `source/src/ashen_core/examples/studies.py` and `meridian.py` in the work folder. The installed guides live in the package’s `docs` directory. Locate them with `& $py -I -B -c "from importlib.resources import files; print(files('ashen_core').joinpath('docs'))"`.

## Constructors and limits

Import the API from `ashen_core`. Units are metres in a right-handed Z-up world. Matrices operate internally on column vectors. A triangle's winding follows the right-hand rule. RGB hex material colours are sRGB. Sun colour is a linear RGB multiplier. Sky colours are display RGB triples, each normally between 0 and 1.

| Constructor or call | Contract |
|---|---|
| `triangles(vertices, faces)` | Three finite XYZ components per vertex and triples of zero-based integer indices. Creates faceted normals. For smooth normals supply expanded arrays to `Mesh(positions, normals, uvs=None, uvs1=None, tangents=None)`, three rows per triangle (with optional `TEXCOORD_0` and `TEXCOORD_1` `N×2` UV arrays, optional `N×4` `(tx, ty, tz, w)` MikkTSpace tangents, and `mesh.compute_tangents()`). |
| `box(width=1, depth=1, height=1)`, `cylinder(radius=.5, height=1, sides=48)` | Centred in XY, bottom at z=0. Positive dimensions. Local meshes are reusable. |
| `prism(profile, depth)` | Convex, counter-clockwise polygon in the XZ plane, extruded along Y and centred on Y=0. Profile vertices supply their own bottom and elevation. |
| `lathe(profile, sides=48)` | Positive-radius (radius,z) rings from bottom to top, revolved about Z and capped. Adjacent rings must differ. |
| `ring(radius, tube, segments=96, sides=10)` | Smooth torus centred at origin in XY. Major radius exceeds tube radius. |
| `TextureMap.from_array(pixels)` / `TextureMap.from_image(pil_img)` | Immutable RGB/RGBA8 2D texture (`1..4096` px per side) for PBR materials. |
| `EnvironmentMap.from_array(pixels)` | Immutable linear RGB `float32` equirectangular HDR environment map (`1..4096` px per side, finite nonnegative radiance clamped to half-float range `65000.0`). |
| `PunctualLight(type="point", position=(0,0,2), direction=(0,0,-1), color=(1,1,1), intensity=1.0, range=None, inner_cone_angle=0.0, outer_cone_angle=pi/4, name="")` | glTF 2.0 `KHR_lights_punctual` directional, point, or spot light (`PunctualLight.directional(...)`, `.point(...)`, `.spot(...)`). `direction` is the unit emission vector from light toward illuminated surfaces; `color` accepts linear RGB floats or `#rrggbb`. |
| `UVTransform(offset=(0,0), rotation=0.0, scale=(1,1))` | glTF 2.0 `KHR_texture_transform` 2D affine UV transform applying `scale`, counter-clockwise `rotation` in radians around `(0, 0)`, and `offset`. |
| `Material(color, roughness=.7, metallic=0, grain=0, reflection=0, clearcoat=0, emissive="#000000", emissive_strength=0, base_texture=None, metallic_roughness_texture=None, normal_texture=None, emissive_texture=None, normal_scale=1.0, occlusion_texture=None, occlusion_strength=1.0, alpha=1.0, alpha_mode="OPAQUE", alpha_cutoff=.5, uv_transform=UVTransform(), base_uv_transform=None, ...)` | Six hex digits for `color` and `emissive`. Surface and opacity controls (`roughness`, `metallic`, `grain`, `reflection`, `clearcoat`, `occlusion_strength`, `alpha`, `alpha_cutoff`) range from 0 to 1; `alpha_mode` is `"OPAQUE"`, `"MASK"` (alpha-tested discard + cutout shadow casting), or `"BLEND"` (back-to-front depth-sorted source-over compositing); `uv_transform` (and per-channel `*_uv_transform` overrides) transforms `TEXCOORD_0` or `TEXCOORD_1` (`*_uv_set=0|1`) across all nine PBR, AO, normal, clearcoat (`clearcoat_roughness`, `clearcoat_texture`, `clearcoat_roughness_texture`, `clearcoat_normal_texture`), transmission (`ior`, `transmission`, `transmission_texture`), and `MASK` shadow passes. |
| `Scene(sun=..., ambient=.39, fog=.009, horizon=(...), zenith=(...), reflection_z=None, surface_time=0, pbr=False, exposure=1.0, fill_color=(.32,.64,.88), fill_power=.45, env_map=None, env_intensity=1.0, env_rotation=0.0, env_background=True, bloom_strength=0.0, bloom_threshold=1.0, bloom_knee=0.5, bloom_radius=0.85, lights=())` | Create an empty scene. Set `pbr=True` to enable Cook-Torrance GGX shading, clearcoat, HDR equirectangular or procedural studio IBL, opposing fill light (`fill_color`, `fill_power >= 0`), and ACES filmic tone mapping (`exposure > 0`). Optional `env_map` (`EnvironmentMap`) drives roughness-mipmapped PBR diffuse/specular/clearcoat IBL (`env_intensity >= 0`, `env_rotation` degrees around `+Z`) and optional HDR skybox rendering (`env_background=True`). Setting `bloom_strength > 0` switches the main pass to an `RGBA16F` linear HDR framebuffer (including `RGBA16F` refractive `scene_grab_map` capture) and runs a 5-mip 13-tap Jimenez dual-filter + 9-tap tent-upsample HDR bloom pyramid with quadratic soft knee (`bloom_threshold >= 0`, `bloom_knee >= 0`, `0 <= bloom_radius <= 1.5`) before ACES filmic tone mapping. |
| `Sun(direction, power=2.0, color=(1,.86,.67))` | Vector points from receiver toward sun. Nonzero direction is normalised. Shadows fall in the opposite direction. |
| `scene.add(mesh, material, position=(0,0,0), rotation=(0,0,0), scale=(1,1,1), casts_shadow=True)` | Apply positive uniform scalar or XYZ scale, then Euler rotations about X, Y, Z in degrees, then translation. Normals use the inverse transpose. Returns an instance. Reuse a mesh across placements. Use `casts_shadow=False` for a distant backdrop or very large receiver. |
| `scene.add_asset(parts, position=(0,0,0), rotation=(0,0,0), scale=(1,1,1), casts_shadow=True, *, include_lights=True)` | Add a sequence of `(Mesh, Material)` pairs (such as `GlbAsset` from `load_glb`) and transform any attached `KHR_lights_punctual` lights (`parts.lights`, up to `MAX_PUNCTUAL_LIGHTS = 32`) into `scene.lights` (`scene.add_light`); returns the list of added instances. |
| `load_hdr(path)` / `load_exr(path)` / `load_environment(path)` | Load a Radiance RGBE (`.hdr` / `.pic`, adaptive RLE or uncompressed) or single-part scanline OpenEXR v2 (`.exr`, `NO`/`RLE`/`ZIPS`/`ZIP` with `HALF`/`FLOAT`/`UINT` channels) equirectangular environment map into an `EnvironmentMap` with zero external C dependencies. |
| `load_obj(path, *, scale=1.0, center=False)` | Load a Wavefront `.obj` mesh (triangulating polygons and computing facet normals when `vn` normals are absent) into a `Mesh`. |
| `load_stl(path, *, scale=1.0, center=False)` | Load a binary or ASCII `.stl` triangle mesh into a `Mesh` with optional centering and uniform scaling. |
| `load_glb(path, *, scale=1.0, center=False, y_up_to_z_up=True, return_lights=False)` | Load a binary glTF 2.0 (`.glb`) file, flattening scene node transforms and extracting `TEXCOORD_0` and `TEXCOORD_1` UVs, embedded `baseColorTexture` (RGB/RGBA) / `metallicRoughnessTexture` / `normalTexture` / `occlusionTexture` (`strength`, `texCoord` `0|1`) / `emissiveTexture`, `KHR_texture_transform` (`offset`, `rotation`, `scale`, `texCoord`), `KHR_materials_clearcoat` (`clearcoatFactor`, `clearcoatRoughnessFactor`, `clearcoatTexture`, `clearcoatRoughnessTexture`, `clearcoatNormalTexture`), `KHR_materials_emissive_strength` (`emissiveStrength`), `KHR_materials_ior` (`ior`), `KHR_materials_transmission` (`transmissionFactor`, `transmissionTexture`), `KHR_materials_volume` (`thicknessFactor`, `thicknessTexture`, `attenuationDistance`, `attenuationColor`), `KHR_materials_sheen`, `KHR_materials_specular`, `KHR_materials_iridescence`, `KHR_materials_unlit`, `KHR_materials_anisotropy` (`anisotropyStrength`, `anisotropyRotation`, `anisotropyTexture`), `KHR_materials_dispersion` (`dispersion`), `KHR_materials_diffuse_transmission` (`diffuseTransmissionFactor`, `diffuseTransmissionTexture`, `diffuseTransmissionColorFactor`, `diffuseTransmissionColorTexture`), `TANGENT` (`VEC4` MikkTSpace normal mapping), `KHR_lights_punctual` (`directional`, `point`, and `spot` lights exposed on `parts.lights` or returned as `(parts, lights)` when `return_lights=True`), `extensionsRequired` validation, and `alphaMode` (`OPAQUE`/`MASK`/`BLEND`) into a `GlbAsset` (`list[tuple[Mesh, Material]]`). |
| `Camera.look_at(eye, target, fov=45, near=.08, far=250, roll=0)` | Independent eye and target, vertical FOV in degrees, positive near < far, optional `roll` banking angle in degrees (positive banks right). Camera can look vertically. |
| `Camera.orbit(target, radius, azimuth, elevation, fov=45, roll=0)` | Angles in degrees. Azimuth starts on +X toward +Y. Positive elevation looks down from above; optional `roll` banks the camera around the sight line. |
| `Renderer(width=1280, height=720, shadow_size=1536, samples=4, *, backend=None, device_index=None)` | Owns an offscreen OpenGL 3.3 context (`backend`: `auto`/`egl`/`x11`/`osmesa` or `ASHEN_GL_BACKEND`; `device_index` or `ASHEN_GL_DEVICE_INDEX` selects an EGL GPU on Linux). Choose MSAA samples 1, 2 or 4. |
| `renderer.render(scene,camera,shadows=True)` | Returns top-down H×W×3 NumPy uint8. Geometry, materials, sun and camera may change between calls. Setting shadows=False gives a matched control. An empty scene renders its sky. |
| `renderer.device` | Dictionary with actual context vendor, renderer, OpenGL version and texture/sample limits. |
| `save_png(path,rgb)` | Write an RGB8 PNG at the explicit .png path. Creates parents. Odd dimensions work. |
| `render_video(renderer, frame_scene, output_path, count, fps=24, start=0, *, subframes=1, shutter=.5, codec="h264", crf=17, preset="medium", ffmpeg_bin=None, overwrite=False)` | Stream rendered RGB frames directly to `ffmpeg` (`h264`, `h264_nvenc`, `h264_videotoolbox`, `hevc` `hvc1`, `hevc_nvenc` `hvc1`, `hevc_videotoolbox` `hvc1`, or 10-bit `prores` / `prores_videotoolbox` `.mov`) with BT.709 tagging and optional motion blur without writing intermediate PNGs (`ashen stream` / `ashen sequence --no-pngs`). |
| `render_sequence(renderer, frame_scene, directory, count, fps=24, start=0, *, subframes=1, shutter=.5)` | Calls `frame_scene(t)` for `i=start` through `start+count-1`, expecting `(Scene, Camera)`. Optional `subframes` (`1..128`) accumulates linear-light temporal motion blur across `shutter` (`(0, 1]`) of each frame interval. Writes `frame_NNNNNN.png` and returns paths. |
| `encode_mp4(directory, output_path, fps=24, start=0, count=None, *, codec="h264", crf=17, preset="medium", ffmpeg_bin=None, overwrite=False)` | Encode `frame_%06d.png` images in `directory` to a BT.709-converted and frame-tagged H.264 (`h264` / `h264_nvenc`), QuickTime-compatible `hvc1` HEVC (`hevc` / `hevc_nvenc`) `.mp4`, or 10-bit 4:2:2 Apple ProRes 422 (`prores`, `yuv422p10le`) `.mov` via `ffmpeg` (compatible with FFmpeg 5–8); also available via `ashen sequence --mp4 --codec` and `ashen encode --codec`. |

The surface pipeline draws directional depth, a sky background and opaque/alpha-blended surfaces, then resolves spatial coverage and reads RGB. In classic mode (`pbr=False`), the shader has a filtered comparison against a fitted orthographic shadow map, hemisphere fill, a roughness-dependent highlight and distance haze that approximates a material's response. When `pbr=True`, the shader enables Cook-Torrance GGX microfacet specular, optional clearcoat, HDR equirectangular (`EnvironmentMap`) or procedural studio softbox IBL, opposing fill light, HDR emissive channels, and ACES filmic tone mapping. There is no arbitrary shader plugin API, transparent volume pass, external network URI fetcher or physical fluid system in this standard scene API.

The directional shadow target stores depth and a two-channel half-float caster slope for each texel. At the default 1536² this adds 9 MiB of nominal texture storage. Nine comparisons preserve the directional cast and correct for sloping geometry.

## Ordered passes · 0.2.9 (unchanged from 0.1.0rc6)

Only for trusted Python code. The optional ashen_core.ordered_v1 module has VERSION 1. Use render(renderer, pack, jobs) with a single-sample Renderer and a list of (non-negative integer frame, fresh PNG path) pairs. Set pack.version to 1. Supply uniquely named prepare and stages callables. bind(host) receives the context, resolved display and keep(resource) for release. prepare runs once. For each Sample(seconds, dx, dy) returned by pack.samples(frame), stages draw in order, leaving RGB on the display. The module averages top-down RGB8 captures, rounds and writes one PNG per job. It returns a trace. See test_ordered.py in the source for a working example. This exposes the graphics context directly. A separate world can add its own rendering and dependencies. The four examples need neither.
