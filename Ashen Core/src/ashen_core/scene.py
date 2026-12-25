# Modified in 2026 by halthinks (ashen-engineX 0.2.2) from Ashen Core 0.1.0rc6:
# added TextureMap, EnvironmentMap, UVTransform, Mesh.uvs/uvs1, PBR/clearcoat/alpha/UV Material fields, Camera roll, and Scene HDR IBL controls.
"""Scene data and coordinate conventions for Ashen Core."""
from dataclasses import dataclass, field
import math

import numpy as np

MAX_TEXTURE_DIMENSION = 4096
MAX_ENV_RADIANCE = 65000.0
_VALID_ALPHA_MODES = frozenset({"OPAQUE", "MASK", "BLEND"})


def vector(value, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError(f"{name} requires three finite numbers")
    return result


def unit(value, name):
    result = vector(value, name)
    length = np.linalg.norm(result)
    if length < 1e-9:
        raise ValueError(f"{name} must have nonzero length")
    return result / length


def _validate_hex_rgb(value, field_name="color"):
    hex_str = value.removeprefix("#")
    if len(hex_str) != 6 or any(c not in "0123456789abcdefABCDEF" for c in hex_str):
        raise ValueError(f"{field_name} must be an RGB hex triplet such as #cb7545")
    return hex_str


def _hex_to_linear_rgb(value):
    hex_str = value.removeprefix("#")
    rgb = np.array([int(hex_str[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _validate_vec2(value, label: str) -> tuple[float, float]:
    if isinstance(value, (str, bytes)) or not hasattr(value, "__len__") or len(value) != 2:
        raise ValueError(f"{label} must be a 2-element numeric sequence")
    out = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float, np.floating, np.integer)):
            raise ValueError(f"{label} components must be finite numbers")
        fval = float(item)
        if not math.isfinite(fval):
            raise ValueError(f"{label} components must be finite numbers")
        out.append(fval)
    return (out[0], out[1])


@dataclass(frozen=True)
class TextureMap:
    """Immutable top-down RGB/RGBA8 2D texture image for PBR materials."""
    width: int
    height: int
    channels: int
    data: bytes

    def __post_init__(self):
        for val, label in ((self.width, "width"), (self.height, "height"), (self.channels, "channels")):
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"TextureMap {label} must be an integer")
        if not (1 <= self.width <= MAX_TEXTURE_DIMENSION and 1 <= self.height <= MAX_TEXTURE_DIMENSION):
            raise ValueError(f"TextureMap dimensions must lie in 1..{MAX_TEXTURE_DIMENSION} (got {self.width}x{self.height})")
        if self.channels not in (3, 4):
            raise ValueError("TextureMap channels must be 3 (RGB) or 4 (RGBA)")
        if not isinstance(self.data, bytes) or len(self.data) != self.width * self.height * self.channels:
            raise ValueError("TextureMap data must be packed bytes matching width * height * channels")

    @classmethod
    def from_array(cls, pixels) -> "TextureMap":
        arr = np.asarray(pixels)
        if arr.dtype != np.uint8:
            raise ValueError("TextureMap.from_array expects a uint8 array")
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        if arr.ndim != 3 or arr.shape[2] not in (3, 4):
            raise ValueError("TextureMap.from_array expects shape H×W×3 or H×W×4")
        h, w, c = arr.shape
        if not (1 <= w <= MAX_TEXTURE_DIMENSION and 1 <= h <= MAX_TEXTURE_DIMENSION):
            raise ValueError(f"TextureMap dimensions must lie in 1..{MAX_TEXTURE_DIMENSION} (got {w}x{h})")
        return cls(int(w), int(h), int(c), np.ascontiguousarray(arr).tobytes())

    @classmethod
    def from_image(cls, image) -> "TextureMap":
        w, h = image.size
        if not (1 <= w <= MAX_TEXTURE_DIMENSION and 1 <= h <= MAX_TEXTURE_DIMENSION):
            raise ValueError(f"TextureMap dimensions must lie in 1..{MAX_TEXTURE_DIMENSION} (got {w}x{h})")
        has_alpha = "A" in image.getbands() or "transparency" in getattr(image, "info", {})
        conv = image.convert("RGBA" if has_alpha else "RGB")
        return cls.from_array(np.asarray(conv, dtype=np.uint8))


@dataclass(frozen=True)
class EnvironmentMap:
    """Immutable top-down linear RGB float32 equirectangular HDR environment map."""
    width: int
    height: int
    data: bytes

    def __post_init__(self):
        for val, label in ((self.width, "width"), (self.height, "height")):
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"EnvironmentMap {label} must be an integer")
        if not (1 <= self.width <= MAX_TEXTURE_DIMENSION and 1 <= self.height <= MAX_TEXTURE_DIMENSION):
            raise ValueError(
                f"EnvironmentMap dimensions must lie in 1..{MAX_TEXTURE_DIMENSION} (got {self.width}x{self.height})"
            )
        if not isinstance(self.data, bytes) or len(self.data) != self.width * self.height * 12:
            raise ValueError("EnvironmentMap data must be packed little-endian float32 RGB bytes (width * height * 12)")
        arr = np.frombuffer(self.data, dtype="<f4")
        if not np.isfinite(arr).all() or (arr < 0.0).any():
            raise ValueError("EnvironmentMap radiance values must be finite and nonnegative")

    @classmethod
    def from_array(cls, pixels) -> "EnvironmentMap":
        arr = np.asarray(pixels)
        if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
            raise ValueError("EnvironmentMap.from_array expects a numeric array")
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        if arr.ndim != 3 or arr.shape[2] not in (3, 4):
            raise ValueError("EnvironmentMap.from_array expects shape H×W×3 or H×W×4")
        rgb = np.asarray(arr[:, :, :3], dtype=np.float32)
        h, w, _ = rgb.shape
        if not (1 <= w <= MAX_TEXTURE_DIMENSION and 1 <= h <= MAX_TEXTURE_DIMENSION):
            raise ValueError(f"EnvironmentMap dimensions must lie in 1..{MAX_TEXTURE_DIMENSION} (got {w}x{h})")
        if not np.isfinite(rgb).all() or (rgb < 0.0).any():
            raise ValueError("EnvironmentMap radiance values must be finite and nonnegative")
        clamped = np.minimum(rgb, np.float32(MAX_ENV_RADIANCE))
        return cls(int(w), int(h), np.ascontiguousarray(clamped, dtype="<f4").tobytes())

    def to_array(self) -> np.ndarray:
        return np.frombuffer(self.data, dtype="<f4").reshape(self.height, self.width, 3).astype(np.float32, copy=True)

    def to_rgba16f_bytes(self) -> bytes:
        rgb = np.minimum(
            np.frombuffer(self.data, dtype="<f4").reshape(self.height, self.width, 3),
            np.float32(MAX_ENV_RADIANCE),
        )
        rgba = np.empty((self.height, self.width, 4), dtype="<f2")
        rgba[:, :, :3] = rgb.astype("<f2")
        rgba[:, :, 3] = np.float16(1.0)
        return np.ascontiguousarray(rgba).tobytes()


@dataclass(frozen=True)
class UVTransform:
    """glTF 2.0 KHR_texture_transform 2D affine UV transform (scale -> rotation in radians -> offset)."""
    offset: tuple[float, float] = (0.0, 0.0)
    rotation: float = 0.0
    scale: tuple[float, float] = (1.0, 1.0)

    def __post_init__(self):
        off = _validate_vec2(self.offset, "UVTransform.offset")
        sc = _validate_vec2(self.scale, "UVTransform.scale")
        if isinstance(self.rotation, bool) or not isinstance(self.rotation, (int, float, np.floating, np.integer)):
            raise ValueError("UVTransform.rotation must be a finite number in radians")
        rot = float(self.rotation)
        if not math.isfinite(rot):
            raise ValueError("UVTransform.rotation must be a finite number in radians")
        object.__setattr__(self, "offset", off)
        object.__setattr__(self, "rotation", rot)
        object.__setattr__(self, "scale", sc)

    def packed(self) -> tuple[float, float, float, float, float, float]:
        c = math.cos(self.rotation)
        s = math.sin(self.rotation)
        sx, sy = self.scale
        tx, ty = self.offset
        return (c * sx, s * sy, -s * sx, c * sy, tx, ty)

    def apply(self, uvs) -> np.ndarray:
        arr = np.asarray(uvs, dtype=np.float64)
        if arr.shape == (2,):
            m00, m01, m10, m11, tx, ty = self.packed()
            return np.array([m00 * arr[0] + m01 * arr[1] + tx, m10 * arr[0] + m11 * arr[1] + ty], dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 2 or not np.isfinite(arr).all():
            raise ValueError("UVTransform.apply expects finite (2,) or (N, 2) UV coordinates")
        m00, m01, m10, m11, tx, ty = self.packed()
        out = np.empty_like(arr, dtype=np.float32)
        out[:, 0] = (m00 * arr[:, 0] + m01 * arr[:, 1] + tx).astype(np.float32)
        out[:, 1] = (m10 * arr[:, 0] + m11 * arr[:, 1] + ty).astype(np.float32)
        return out


def _coerce_texture(value, field_name: str) -> TextureMap | None:
    if value is None or isinstance(value, TextureMap):
        return value
    if isinstance(value, np.ndarray):
        return TextureMap.from_array(value)
    raise TypeError(f"{field_name} must be a TextureMap, uint8 ndarray, or None")


def _validate_uv_set(value, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) not in (0, 1):
        raise ValueError(f"{label} must be 0 (TEXCOORD_0) or 1 (TEXCOORD_1)")
    return int(value)


@dataclass(eq=False)
class Mesh:
    """Local triangle vertices, normals, and optional TEXCOORD_0 / TEXCOORD_1 UV sets, expanded in draw order."""
    positions: np.ndarray
    normals: np.ndarray
    uvs: np.ndarray | None = None
    uvs1: np.ndarray | None = None

    def __post_init__(self):
        p, n = (np.array(data, dtype='f4', copy=True) for data in (self.positions, self.normals))
        if p.ndim != 2 or p.shape[1] != 3 or len(p) == 0 or len(p) % 3 or p.shape != n.shape:
            raise ValueError("Mesh needs N×3 positions and normals with N divisible by three")
        if not np.isfinite(p).all() or not np.isfinite(n).all():
            raise ValueError("Mesh vertices and normals must be finite")
        lengths = np.linalg.norm(n.astype('f8'), axis=1)
        if not np.isfinite(lengths).all() or np.any(lengths < 1e-8):
            raise ValueError("Mesh vertices and normals must be finite with nonzero normals")
        if self.uvs is not None:
            uv = np.array(self.uvs, dtype='f4', copy=True)
            if uv.ndim != 2 or uv.shape != (len(p), 2) or not np.isfinite(uv).all():
                raise ValueError("Mesh uvs must be finite N×2 coordinates matching positions")
            self.uvs = uv
        if self.uvs1 is not None:
            uv1 = np.array(self.uvs1, dtype='f4', copy=True)
            if uv1.ndim != 2 or uv1.shape != (len(p), 2) or not np.isfinite(uv1).all():
                raise ValueError("Mesh uvs1 must be finite N×2 coordinates matching positions")
            self.uvs1 = uv1
        self.positions, self.normals = p, n


@dataclass(frozen=True)
class Material:
    color: str
    roughness: float = 0.7
    metallic: float = 0.0
    grain: float = 0.0
    reflection: float = 0.0
    clearcoat: float = 0.0
    emissive: str = "#000000"
    emissive_strength: float = 0.0
    base_texture: TextureMap | None = None
    metallic_roughness_texture: TextureMap | None = None
    normal_texture: TextureMap | None = None
    emissive_texture: TextureMap | None = None
    normal_scale: float = 1.0
    occlusion_texture: TextureMap | None = None
    occlusion_strength: float = 1.0
    alpha: float = 1.0
    alpha_mode: str = "OPAQUE"
    alpha_cutoff: float = 0.5
    uv_transform: UVTransform = field(default_factory=UVTransform)
    base_uv_transform: UVTransform | None = None
    metallic_roughness_uv_transform: UVTransform | None = None
    normal_uv_transform: UVTransform | None = None
    emissive_uv_transform: UVTransform | None = None
    occlusion_uv_transform: UVTransform | None = None
    clearcoat_roughness: float = 0.08
    clearcoat_texture: TextureMap | None = None
    clearcoat_roughness_texture: TextureMap | None = None
    clearcoat_normal_texture: TextureMap | None = None
    clearcoat_normal_scale: float = 1.0
    clearcoat_uv_transform: UVTransform | None = None
    clearcoat_roughness_uv_transform: UVTransform | None = None
    clearcoat_normal_uv_transform: UVTransform | None = None
    base_uv_set: int = 0
    metallic_roughness_uv_set: int = 0
    normal_uv_set: int = 0
    emissive_uv_set: int = 0
    occlusion_uv_set: int = 0
    clearcoat_uv_set: int = 0
    clearcoat_roughness_uv_set: int = 0
    clearcoat_normal_uv_set: int = 0

    def __post_init__(self):
        _validate_hex_rgb(self.color, "color")
        _validate_hex_rgb(self.emissive, "emissive")
        for val, label in (
            (self.roughness, "roughness"),
            (self.metallic, "metallic"),
            (self.grain, "grain"),
            (self.reflection, "reflection"),
            (self.clearcoat, "clearcoat"),
            (self.clearcoat_roughness, "clearcoat_roughness"),
            (self.occlusion_strength, "occlusion_strength"),
            (self.alpha, "alpha"),
            (self.alpha_cutoff, "alpha_cutoff"),
        ):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or not (0.0 <= float(val) <= 1.0):
                raise ValueError(f"{label} must lie between 0 and 1")
        if isinstance(self.emissive_strength, bool) or not isinstance(self.emissive_strength, (int, float)) or not math.isfinite(self.emissive_strength) or self.emissive_strength < 0:
            raise ValueError("emissive_strength must be finite and nonnegative")
        for scale_val, scale_label in (
            (self.normal_scale, "normal_scale"),
            (self.clearcoat_normal_scale, "clearcoat_normal_scale"),
        ):
            if isinstance(scale_val, bool) or not isinstance(scale_val, (int, float)) or not math.isfinite(scale_val) or scale_val < 0:
                raise ValueError(f"{scale_label} must be finite and nonnegative")
        if not isinstance(self.alpha_mode, str) or self.alpha_mode.strip().upper() not in _VALID_ALPHA_MODES:
            raise ValueError(f"alpha_mode must be one of {sorted(_VALID_ALPHA_MODES)}")
        object.__setattr__(self, "alpha_mode", self.alpha_mode.strip().upper())
        for attr in (
            "base_texture",
            "metallic_roughness_texture",
            "normal_texture",
            "emissive_texture",
            "occlusion_texture",
            "clearcoat_texture",
            "clearcoat_roughness_texture",
            "clearcoat_normal_texture",
        ):
            object.__setattr__(self, attr, _coerce_texture(getattr(self, attr), attr))
        if not isinstance(self.uv_transform, UVTransform):
            raise TypeError("uv_transform must be a UVTransform")
        for uv_attr in (
            "base_uv_transform",
            "metallic_roughness_uv_transform",
            "normal_uv_transform",
            "emissive_uv_transform",
            "occlusion_uv_transform",
            "clearcoat_uv_transform",
            "clearcoat_roughness_uv_transform",
            "clearcoat_normal_uv_transform",
        ):
            uv_val = getattr(self, uv_attr)
            if uv_val is not None and not isinstance(uv_val, UVTransform):
                raise TypeError(f"{uv_attr} must be a UVTransform or None")
        for set_attr in (
            "base_uv_set",
            "metallic_roughness_uv_set",
            "normal_uv_set",
            "emissive_uv_set",
            "occlusion_uv_set",
            "clearcoat_uv_set",
            "clearcoat_roughness_uv_set",
            "clearcoat_normal_uv_set",
        ):
            object.__setattr__(self, set_attr, _validate_uv_set(getattr(self, set_attr), set_attr))

    def effective_uv_transforms(self) -> tuple[UVTransform, UVTransform, UVTransform, UVTransform, UVTransform, UVTransform, UVTransform, UVTransform]:
        default_uv = self.uv_transform
        return (
            self.base_uv_transform if self.base_uv_transform is not None else default_uv,
            self.metallic_roughness_uv_transform if self.metallic_roughness_uv_transform is not None else default_uv,
            self.normal_uv_transform if self.normal_uv_transform is not None else default_uv,
            self.emissive_uv_transform if self.emissive_uv_transform is not None else default_uv,
            self.occlusion_uv_transform if self.occlusion_uv_transform is not None else default_uv,
            self.clearcoat_uv_transform if self.clearcoat_uv_transform is not None else default_uv,
            self.clearcoat_roughness_uv_transform if self.clearcoat_roughness_uv_transform is not None else default_uv,
            self.clearcoat_normal_uv_transform if self.clearcoat_normal_uv_transform is not None else default_uv,
        )

    def effective_uv_sets(self) -> tuple[int, int, int, int, int, int, int, int]:
        return (
            self.base_uv_set,
            self.metallic_roughness_uv_set,
            self.normal_uv_set,
            self.emissive_uv_set,
            self.occlusion_uv_set,
            self.clearcoat_uv_set,
            self.clearcoat_roughness_uv_set,
            self.clearcoat_normal_uv_set,
        )

    def linear_rgb(self):
        return _hex_to_linear_rgb(self.color)

    def emissive_linear_rgb(self):
        if self.emissive_strength <= 0.0:
            return np.zeros(3, dtype=float)
        return _hex_to_linear_rgb(self.emissive) * float(self.emissive_strength)


@dataclass(frozen=True)
class Camera:
    eye: tuple
    target: tuple
    fov: float = 45
    near: float = 0.08
    far: float = 250
    roll: float = 0.0

    @classmethod
    def look_at(cls, eye, target, fov=45, near=0.08, far=250, roll=0.0):
        return cls(tuple(eye), tuple(target), fov, near, far, roll)

    @classmethod
    def orbit(cls, target, radius, azimuth, elevation, fov=45, roll=0.0):
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("orbit radius must be positive")
        a, e = np.radians([azimuth, elevation])
        offset = radius * np.array([np.cos(a)*np.cos(e), np.sin(a)*np.cos(e), np.sin(e)])
        return cls.look_at(vector(target, "target") + offset, target, fov, roll=roll)

    def matrix(self, aspect):
        if not (isinstance(aspect, (int, float)) and not isinstance(aspect, bool) and math.isfinite(aspect) and aspect > 0):
            raise ValueError("camera aspect must be finite and positive")
        if not 0 < self.near < self.far or not 1 < self.fov < 175 or not np.isfinite(self.far):
            raise ValueError("camera needs 0 < near < far and a vertical FOV in (1,175)")
        if isinstance(self.roll, bool) or not isinstance(self.roll, (int, float)) or not math.isfinite(self.roll):
            raise ValueError("camera roll must be finite")
        view = view_matrix(self.eye, self.target, self.roll)
        focal = 1 / np.tan(np.radians(self.fov) / 2)
        n, f = self.near, self.far
        proj = np.array([[focal/aspect,0,0,0],[0,focal,0,0],[0,0,-(f+n)/(f-n),-2*f*n/(f-n)],[0,0,-1,0]])
        return proj @ view


def view_matrix(eye, target, roll=0.0):
    if isinstance(roll, bool) or not isinstance(roll, (int, float)) or not math.isfinite(roll):
        raise ValueError("camera roll must be finite")
    eye = vector(eye, "eye")
    ahead = unit(vector(target, "target") - eye, "view direction")
    up_ref = (0, 1, 0) if abs(ahead[2]) > 0.999 else (0, 0, 1)
    right = unit(np.cross(ahead, up_ref), "camera right")
    cam_up = np.cross(right, ahead)
    if roll:
        angle = np.radians(float(roll))
        c, s = float(np.cos(angle)), float(np.sin(angle))
        right, cam_up = c * right - s * cam_up, s * right + c * cam_up
    axes = np.array([right, cam_up, -ahead])
    result = np.eye(4)
    result[:3,:3], result[:3,3] = axes, -axes @ eye
    return result


@dataclass(frozen=True)
class Sun:
    direction: tuple = (-0.55, -0.55, 0.8)
    power: float = 2.0
    color: tuple = (1.0, 0.86, 0.67)

    def __post_init__(self):
        unit(self.direction, "sun direction")
        if not np.isfinite(self.power) or self.power < 0 or (vector(self.color, "sun color") < 0).any():
            raise ValueError("sun intensity and linear color must be nonnegative")


@dataclass
class Instance:
    mesh: Mesh
    material: Material
    position: np.ndarray
    transform: np.ndarray
    casts_shadow: bool


@dataclass
class Scene:
    sun: Sun = field(default_factory=Sun)
    ambient: float = 0.39
    fog: float = 0.009
    horizon: tuple = (0.62, 0.69, 0.68)
    zenith: tuple = (0.10, 0.23, 0.36)
    reflection_z: float | None = None
    surface_time: float = 0.0
    pbr: bool = False
    exposure: float = 1.0
    fill_color: tuple = (0.32, 0.64, 0.88)
    fill_power: float = 0.45
    env_map: EnvironmentMap | None = None
    env_intensity: float = 1.0
    env_rotation: float = 0.0
    env_background: bool = True
    objects: list = field(default_factory=list, init=False)

    def add(self, mesh, material, position=(0,0,0), rotation=(0,0,0), scale=(1,1,1), casts_shadow=True):
        if not isinstance(mesh, Mesh) or not isinstance(material, Material):
            raise TypeError("add requires a Mesh and Material")
        angles = np.radians(vector(rotation, "rotation"))
        sx, sy, sz = np.sin(angles)
        cx, cy, cz = np.cos(angles)
        rx = np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
        ry = np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])
        rz = np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]])
        sizes = np.full(3, scale, dtype=float) if np.isscalar(scale) else vector(scale, "scale")
        if not np.isfinite(sizes).all() or np.any(sizes <= 0):
            raise ValueError("scale must be finite and positive")
        instance = Instance(mesh, material, vector(position, "position"), rz @ ry @ rx @ np.diag(sizes), bool(casts_shadow))
        self.objects.append(instance)
        return instance

    def add_asset(self, parts, position=(0,0,0), rotation=(0,0,0), scale=(1,1,1), casts_shadow=True):
        """Add a list of (Mesh, Material) pairs returned by load_glb."""
        added = []
        for mesh, mat in parts:
            added.append(self.add(mesh, mat, position=position, rotation=rotation, scale=scale, casts_shadow=casts_shadow))
        return added
