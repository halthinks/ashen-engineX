# Ashen Core 0.2.0 (ashen-engineX)

General-purpose cross-platform and PBR release built on Ashen Core 0.1.0rc6:

- **Headless Linux & Python 3.10+ Support**: Automatic OpenGL 3.3 `egl` -> `x11` -> `osmesa` backend selection, multi-GPU `--device-index` / `ASHEN_GL_DEVICE_INDEX` support, and Colab/container NVIDIA EGL ICD auto-registration (`scripts/setup_linux.sh`).
- **Cook-Torrance GGX PBR Pipeline**: Optional `Scene(pbr=True, exposure=..., fill_color=..., fill_power=...)` mode with GGX microfacet specular, Smith-Schlick masking, `Material(clearcoat=..., emissive=..., emissive_strength=...)`, studio softbox IBL, procedural grain micro-normals, and ACES filmic tone mapping (`pbr=False` preserves full 0.1.0rc6 backward compatibility).
- **Native 3D Mesh Loaders**: `load_obj`, `load_stl` (binary & ASCII), and `load_glb` (binary glTF 2.0 with node hierarchy transforms and PBR/clearcoat/emissive material extraction) plus `Scene.add_asset()`.
- **Direct Video Export & 8K Streaming Examples**: `encode_mp4()`, `ashen sequence --mp4`, `ashen encode`, `examples/pbr_studio_demo.py`, and `examples/nvenc_8k_stream.py`.

# Ashen Core 0.1.0rc6

Core works alone or with Ashen Bridge 0.1.0rc6. This edition checks Python, the bootstrap and the new project's pip before downloads. It verifies the locked local packages and the installed versions. The pip lock is 26.3.1. Rendering dependencies are unchanged.

The original copper sunset and full Bridge flight play individually at native size. The visitor directs any changes. The setup checks, twelve renderer tests, five launcher tests and three ordered-pass tests remain. No changes to the renderer, shaders, art, camera, lighting or sampling.
