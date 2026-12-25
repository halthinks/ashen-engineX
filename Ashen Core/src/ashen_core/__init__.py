# Modified in 2026 by halthinks (ashen-engineX 0.2.4) from Ashen Core 0.1.0rc6:
# exported TextureMap, EnvironmentMap, UVTransform, PunctualLight, MAX_PUNCTUAL_LIGHTS, GlbAsset, SUPPORTED_GLTF_EXTENSIONS, load_obj, load_stl, load_glb, load_hdr, load_exr, load_environment, render_video, and encode_mp4; bumped __version__ to 0.2.4.
"""Small 3D graphics engine for calm architectural and sculptural worlds."""
from .geometry import box, cylinder, lathe, prism, ring, triangles
from .loaders import (
    GlbAsset,
    SUPPORTED_GLTF_EXTENSIONS,
    load_environment,
    load_exr,
    load_glb,
    load_hdr,
    load_obj,
    load_stl,
)
from .output import encode_mp4, render_sequence, render_video, save_png
from .renderer import Renderer
from .scene import (
    MAX_PUNCTUAL_LIGHTS,
    Camera,
    EnvironmentMap,
    Instance,
    Material,
    Mesh,
    PunctualLight,
    Scene,
    Sun,
    TextureMap,
    UVTransform,
)

__version__ = "0.2.4"
__all__ = [
    "Camera", "EnvironmentMap", "GlbAsset", "Instance", "MAX_PUNCTUAL_LIGHTS",
    "Material", "Mesh", "PunctualLight", "Renderer", "Scene", "Sun",
    "SUPPORTED_GLTF_EXTENSIONS", "TextureMap", "UVTransform",
    "box", "cylinder", "encode_mp4", "lathe", "load_environment", "load_exr", "load_glb",
    "load_hdr", "load_obj", "load_stl", "prism", "render_sequence", "render_video",
    "ring", "save_png", "triangles",
]
