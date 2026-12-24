# Modified in 2026 by halthinks (ashen-engineX 0.2.0) from Ashen Core 0.1.0rc6:
# exported __version__, TextureMap, encode_mp4, render_video, and 3D mesh loaders (load_glb, load_obj, load_stl).
from .scene import Camera, Material, Mesh, Scene, Sun, TextureMap
from .geometry import box, cylinder, lathe, prism, ring, triangles
from .loaders import load_glb, load_obj, load_stl
from .output import encode_mp4, render_sequence, render_video, save_png
from .renderer import Renderer

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "Camera",
    "Material",
    "Mesh",
    "Scene",
    "Sun",
    "TextureMap",
    "Renderer",
    "box",
    "cylinder",
    "lathe",
    "prism",
    "ring",
    "triangles",
    "load_glb",
    "load_obj",
    "load_stl",
    "encode_mp4",
    "render_sequence",
    "render_video",
    "save_png",
]
