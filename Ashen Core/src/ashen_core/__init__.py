# Modified in 2026 by halthinks (ashen-engineX 0.2.1) from Ashen Core 0.1.0rc6:
# exported __version__, TextureMap, EnvironmentMap, UVTransform, video encoders, and 3D/HDR loaders.
from .scene import Camera, EnvironmentMap, Material, Mesh, Scene, Sun, TextureMap, UVTransform
from .geometry import box, cylinder, lathe, prism, ring, triangles
from .loaders import load_environment, load_exr, load_glb, load_hdr, load_obj, load_stl
from .output import encode_mp4, render_sequence, render_video, save_png
from .renderer import Renderer

__version__ = "0.2.1"

__all__ = [
    "__version__",
    "Camera",
    "EnvironmentMap",
    "Material",
    "Mesh",
    "Scene",
    "Sun",
    "TextureMap",
    "UVTransform",
    "Renderer",
    "box",
    "cylinder",
    "lathe",
    "prism",
    "ring",
    "triangles",
    "load_environment",
    "load_exr",
    "load_glb",
    "load_hdr",
    "load_obj",
    "load_stl",
    "encode_mp4",
    "render_sequence",
    "render_video",
    "save_png",
]
