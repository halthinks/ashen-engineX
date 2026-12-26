# Modified in 2026 by halthinks (ashen-engineX 0.2.9) from Ashen Core 0.1.0rc6:
# added TextureMap, EnvironmentMap, UVTransform, PunctualLight, Mesh.uvs/uvs1/tangents + compute_tangents(), PBR/clearcoat/IOR/transmission/sheen/specular/alpha/UV Material fields, Camera roll, and Scene HDR IBL & KHR_lights_punctual controls.
"""Scene data and coordinate conventions for Ashen Core."""
from dataclasses import dataclass, field
import math

import numpy as np

MAX_TEXTURE_DIMENSION = 4096
MAX_ENV_RADIANCE = 65000.0
MAX_PUNCTUAL_LIGHTS = 32
_VALID_ALPHA_MODES = frozenset({"OPAQUE", "MASK", "BLEND"})
_VALID_LIGHT_TYPES = frozenset({"directional", "point", "spot"})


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


def _validate_rgb_factor(value, label: str, *, clamp_upper: bool) -> tuple[float, float, float]:
    if isinstance(value, str):
        _validate_hex_rgb(value, label)
        arr = _hex_to_linear_rgb(value)
        return (float(arr[0]), float(arr[1]), float(arr[2]))
    if isinstance(value, (bytes, bytearray)) or not hasattr(value, "__len__") or len(value) != 3:
        raise ValueError(f"{label} requires three finite numbers or a #rrggbb hex triplet")
    out = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float, np.floating, np.integer)):
            raise ValueError(f"{label} components must be finite numbers")
        fval = float(item)
        if not math.isfinite(fval) or fval < 0.0:
            raise ValueError(f"{label} components must be finite and nonnegative")
        if clamp_upper and fval > 1.0:
            raise ValueError(f"{label} components must lie between 0 and 1")
        out.append(fval)
    return (out[0], out[1], out[2])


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
    """Local triangle vertices, normals, optional TEXCOORD_0 / TEXCOORD_1 UVs, and optional VEC4 tangents, expanded in draw order."""
    positions: np.ndarray
    normals: np.ndarray
    uvs: np.ndarray | None = None
    uvs1: np.ndarray | None = None
    tangents: np.ndarray | None = None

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
        if self.tangents is not None:
            raw_tan = np.asarray(self.tangents)
            if raw_tan.dtype == np.bool_ or not np.issubdtype(raw_tan.dtype, np.number):
                raise ValueError("Mesh tangents must be numeric N×4 vectors")
            tan = np.array(raw_tan, dtype='f4', copy=True)
            if tan.ndim != 2 or tan.shape != (len(p), 4) or not np.isfinite(tan).all():
                raise ValueError("Mesh tangents must be finite N×4 (tx, ty, tz, w) vectors matching positions")
            w = tan[:, 3].astype('f8')
            zero_mask = np.abs(w) < 1e-6
            valid_w = zero_mask | (np.abs(np.abs(w) - 1.0) <= 0.1)
            if not np.all(valid_w):
                raise ValueError("Mesh tangent handedness w must be -1.0, +1.0 (or 0.0 sentinel)")
            active = ~zero_mask
            if np.any(active):
                t_lens = np.linalg.norm(tan[active, :3].astype('f8'), axis=1)
                if not np.isfinite(t_lens).all() or np.any(t_lens < 1e-8):
                    raise ValueError("Mesh tangents with nonzero w must have nonzero xyz length")
                tan[active, :3] = (tan[active, :3].astype('f8') / t_lens[:, None]).astype('f4')
                tan[active, 3] = np.where(w[active] < 0.0, -1.0, 1.0).astype('f4')
            if np.any(zero_mask):
                tan[zero_mask] = 0.0
            self.tangents = tan
        self.positions, self.normals = p, n

    def compute_tangents(self) -> "Mesh":
        """Compute per-vertex MikkTSpace-compatible VEC4 (tx, ty, tz, w) tangents from positions, normals, and TEXCOORD_0 uvs."""
        if self.uvs is None:
            raise ValueError("Mesh.compute_tangents() requires TEXCOORD_0 uvs")
        pos = self.positions.astype(np.float64)
        nrm = self.normals.astype(np.float64)
        nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        uv = self.uvs.astype(np.float64)

        n_tris = len(pos) // 3
        p_tri = pos.reshape(n_tris, 3, 3)
        uv_tri = uv.reshape(n_tris, 3, 2)
        dp1 = p_tri[:, 1] - p_tri[:, 0]
        dp2 = p_tri[:, 2] - p_tri[:, 0]
        du1 = uv_tri[:, 1, 0] - uv_tri[:, 0, 0]
        du2 = uv_tri[:, 2, 0] - uv_tri[:, 0, 0]
        # glTF V increases downward while normal-map +Y (green) points upward (-V)
        dv1_up = -(uv_tri[:, 1, 1] - uv_tri[:, 0, 1])
        dv2_up = -(uv_tri[:, 2, 1] - uv_tri[:, 0, 1])

        det = du1 * dv2_up - du2 * dv1_up
        valid = np.abs(det) > 1e-12
        inv_det = np.where(valid, 1.0 / np.where(valid, det, 1.0), 0.0)
        tri_t = (dp1 * dv2_up[:, None] - dp2 * dv1_up[:, None]) * inv_det[:, None]
        tri_b = (dp2 * du1[:, None] - dp1 * du2[:, None]) * inv_det[:, None]

        # Weld identical (position, normal, uv) corners so smooth-shaded triangles share averaged MikkTSpace tangents
        quant = np.hstack((
            np.round(pos * 1e6).astype(np.int64),
            np.round(nrm * 1e5).astype(np.int64),
            np.round(uv * 1e6).astype(np.int64),
        ))
        _, inv_idx = np.unique(quant, axis=0, return_inverse=True)
        n_unique = int(inv_idx.max()) + 1
        acc_t = np.zeros((n_unique, 3), dtype=np.float64)
        acc_b = np.zeros((n_unique, 3), dtype=np.float64)
        rep_t = np.repeat(tri_t, 3, axis=0)
        rep_b = np.repeat(tri_b, 3, axis=0)
        np.add.at(acc_t, inv_idx, rep_t)
        np.add.at(acc_b, inv_idx, rep_b)

        vt = acc_t[inv_idx]
        vb = acc_b[inv_idx]
        ortho_t = vt - nrm * np.sum(nrm * vt, axis=1, keepdims=True)
        t_len = np.linalg.norm(ortho_t, axis=1, keepdims=True)
        degen = t_len[:, 0] < 1e-10
        if np.any(degen):
            up_ref = np.where(np.abs(nrm[:, 2:3]) > 0.92, np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 1.0]]))
            fallback_t = np.cross(up_ref, nrm)
            fb_len = np.maximum(np.linalg.norm(fallback_t, axis=1, keepdims=True), 1e-12)
            ortho_t[degen] = (fallback_t / fb_len)[degen]
            t_len[degen] = 1.0
        unit_t = ortho_t / t_len
        handed = np.where(np.sum(np.cross(nrm, unit_t) * vb, axis=1) < 0.0, -1.0, 1.0)
        tan_out = np.column_stack((unit_t, handed)).astype(np.float32)
        return Mesh(self.positions, self.normals, self.uvs, self.uvs1, tan_out)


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
    ior: float = 1.5
    transmission: float = 0.0
    transmission_texture: TextureMap | None = None
    transmission_uv_transform: UVTransform | None = None
    transmission_uv_set: int = 0
    sheen_color: tuple[float, float, float] | str = (0.0, 0.0, 0.0)
    sheen_roughness: float = 0.0
    sheen_color_texture: TextureMap | None = None
    sheen_roughness_texture: TextureMap | None = None
    sheen_color_uv_transform: UVTransform | None = None
    sheen_roughness_uv_transform: UVTransform | None = None
    sheen_color_uv_set: int = 0
    sheen_roughness_uv_set: int = 0
    specular: float = 1.0
    specular_color: tuple[float, float, float] | str = (1.0, 1.0, 1.0)
    specular_texture: TextureMap | None = None
    specular_color_texture: TextureMap | None = None
    specular_uv_transform: UVTransform | None = None
    specular_color_uv_transform: UVTransform | None = None
    specular_uv_set: int = 0
    specular_color_uv_set: int = 0
    thickness: float = 0.0
    thickness_texture: TextureMap | None = None
    thickness_uv_transform: UVTransform | None = None
    thickness_uv_set: int = 0
    attenuation_distance: float | None = None
    attenuation_color: tuple[float, float, float] | str = (1.0, 1.0, 1.0)
    unlit: bool = False
    iridescence: float = 0.0
    iridescence_ior: float = 1.3
    iridescence_thickness_min: float = 100.0
    iridescence_thickness_max: float = 400.0
    iridescence_texture: TextureMap | None = None
    iridescence_thickness_texture: TextureMap | None = None
    iridescence_uv_transform: UVTransform | None = None
    iridescence_thickness_uv_transform: UVTransform | None = None
    iridescence_uv_set: int = 0
    iridescence_thickness_uv_set: int = 0
    anisotropy: float = 0.0
    anisotropy_rotation: float = 0.0
    anisotropy_texture: TextureMap | None = None
    anisotropy_uv_transform: UVTransform | None = None
    anisotropy_uv_set: int = 0
    dispersion: float = 0.0
    diffuse_transmission: float = 0.0
    diffuse_transmission_color: tuple[float, float, float] | str = (1.0, 1.0, 1.0)
    diffuse_transmission_texture: TextureMap | None = None
    diffuse_transmission_color_texture: TextureMap | None = None
    diffuse_transmission_uv_transform: UVTransform | None = None
    diffuse_transmission_color_uv_transform: UVTransform | None = None
    diffuse_transmission_uv_set: int = 0
    diffuse_transmission_color_uv_set: int = 0
    emissive_color: tuple[float, float, float] | str | None = None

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
            (self.transmission, "transmission"),
            (self.sheen_roughness, "sheen_roughness"),
            (self.specular, "specular"),
            (self.iridescence, "iridescence"),
            (self.anisotropy, "anisotropy"),
            (self.diffuse_transmission, "diffuse_transmission"),
        ):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or not (0.0 <= float(val) <= 1.0):
                raise ValueError(f"{label} must lie between 0 and 1")
        if isinstance(self.ior, bool) or not isinstance(self.ior, (int, float)) or not math.isfinite(float(self.ior)):
            raise ValueError("ior must be a finite number (0.0 or >= 1.0)")
        f_ior = float(self.ior)
        if f_ior != 0.0 and f_ior < 1.0:
            raise ValueError(f"ior must be >= 1.0 (or 0.0 for infinite-IOR compatibility mode), got {self.ior!r}")
        object.__setattr__(self, "ior", f_ior)
        object.__setattr__(self, "sheen_color", _validate_rgb_factor(self.sheen_color, "sheen_color", clamp_upper=True))
        object.__setattr__(self, "specular_color", _validate_rgb_factor(self.specular_color, "specular_color", clamp_upper=False))
        object.__setattr__(self, "attenuation_color", _validate_rgb_factor(self.attenuation_color, "attenuation_color", clamp_upper=True))
        object.__setattr__(self, "diffuse_transmission_color", _validate_rgb_factor(self.diffuse_transmission_color, "diffuse_transmission_color", clamp_upper=True))
        if self.emissive_color is not None:
            object.__setattr__(self, "emissive_color", _validate_rgb_factor(self.emissive_color, "emissive_color", clamp_upper=True))
        if not isinstance(self.unlit, bool):
            raise ValueError("unlit must be a bool")
        for nonneg_val, nonneg_label in (
            (self.thickness, "thickness"),
            (self.iridescence_thickness_min, "iridescence_thickness_min"),
            (self.iridescence_thickness_max, "iridescence_thickness_max"),
            (self.dispersion, "dispersion"),
        ):
            if isinstance(nonneg_val, bool) or not isinstance(nonneg_val, (int, float)) or not math.isfinite(float(nonneg_val)) or float(nonneg_val) < 0.0:
                raise ValueError(f"{nonneg_label} must be finite and nonnegative")
            object.__setattr__(self, nonneg_label, float(nonneg_val))
        if isinstance(self.iridescence_ior, bool) or not isinstance(self.iridescence_ior, (int, float)) or not math.isfinite(float(self.iridescence_ior)) or float(self.iridescence_ior) < 1.0:
            raise ValueError("iridescence_ior must be a finite number >= 1.0")
        object.__setattr__(self, "iridescence_ior", float(self.iridescence_ior))
        if isinstance(self.anisotropy_rotation, bool) or not isinstance(self.anisotropy_rotation, (int, float)) or not math.isfinite(float(self.anisotropy_rotation)):
            raise ValueError("anisotropy_rotation must be a finite number in radians")
        object.__setattr__(self, "anisotropy_rotation", float(self.anisotropy_rotation))
        if self.attenuation_distance is None:
            object.__setattr__(self, "attenuation_distance", math.inf)
        else:
            if isinstance(self.attenuation_distance, bool) or not isinstance(self.attenuation_distance, (int, float)) or math.isnan(float(self.attenuation_distance)):
                raise ValueError("attenuation_distance must be a positive number or None/+inf")
            f_ad = float(self.attenuation_distance)
            if f_ad <= 0.0:
                raise ValueError("attenuation_distance must be strictly positive (> 0.0)")
            object.__setattr__(self, "attenuation_distance", f_ad)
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
            "transmission_texture",
            "sheen_color_texture",
            "sheen_roughness_texture",
            "specular_texture",
            "specular_color_texture",
            "thickness_texture",
            "iridescence_texture",
            "iridescence_thickness_texture",
            "anisotropy_texture",
            "diffuse_transmission_texture",
            "diffuse_transmission_color_texture",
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
            "transmission_uv_transform",
            "sheen_color_uv_transform",
            "sheen_roughness_uv_transform",
            "specular_uv_transform",
            "specular_color_uv_transform",
            "thickness_uv_transform",
            "iridescence_uv_transform",
            "iridescence_thickness_uv_transform",
            "anisotropy_uv_transform",
            "diffuse_transmission_uv_transform",
            "diffuse_transmission_color_uv_transform",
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
            "transmission_uv_set",
            "sheen_color_uv_set",
            "sheen_roughness_uv_set",
            "specular_uv_set",
            "specular_color_uv_set",
            "thickness_uv_set",
            "iridescence_uv_set",
            "iridescence_thickness_uv_set",
            "anisotropy_uv_set",
            "diffuse_transmission_uv_set",
            "diffuse_transmission_color_uv_set",
        ):
            object.__setattr__(self, set_attr, _validate_uv_set(getattr(self, set_attr), set_attr))

    def dielectric_f0(self) -> float:
        """Return Khronos KHR_materials_ior dielectric normal-incidence Fresnel reflectance F0 (1.0 when ior == 0.0)."""
        if self.ior == 0.0:
            return 1.0
        r = (self.ior - 1.0) / (self.ior + 1.0)
        return float(r * r)

    def volume_attenuation_coeff(self) -> tuple[float, float, float]:
        """Return Beer-Lambert per-unit-distance extinction sigma_t = -ln(attenuation_color) / attenuation_distance."""
        d = float(self.attenuation_distance)
        if not math.isfinite(d) or d <= 0.0:
            return (0.0, 0.0, 0.0)
        return tuple(-math.log(max(float(c), 1e-6)) / d for c in self.attenuation_color)

    def dispersive_iors(self) -> tuple[float, float, float]:
        """Return Khronos KHR_materials_dispersion Fraunhofer (R, G, B) indices of refraction clamped >= 1.0."""
        if self.ior == 0.0:
            return (0.0, 0.0, 0.0)
        half_spread = (float(self.ior) - 1.0) * 0.025 * float(self.dispersion)
        return (
            max(1.0, float(self.ior) - half_spread),
            max(1.0, float(self.ior)),
            max(1.0, float(self.ior) + half_spread),
        )

    def effective_uv_transforms(self) -> tuple[UVTransform, ...]:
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
            self.transmission_uv_transform if self.transmission_uv_transform is not None else default_uv,
            self.sheen_color_uv_transform if self.sheen_color_uv_transform is not None else default_uv,
            self.sheen_roughness_uv_transform if self.sheen_roughness_uv_transform is not None else default_uv,
            self.specular_color_uv_transform if self.specular_color_uv_transform is not None else default_uv,
            self.specular_uv_transform if self.specular_uv_transform is not None else default_uv,
            self.thickness_uv_transform if self.thickness_uv_transform is not None else default_uv,
            self.iridescence_uv_transform if self.iridescence_uv_transform is not None else default_uv,
            self.iridescence_thickness_uv_transform if self.iridescence_thickness_uv_transform is not None else default_uv,
            self.anisotropy_uv_transform if self.anisotropy_uv_transform is not None else default_uv,
            self.diffuse_transmission_uv_transform if self.diffuse_transmission_uv_transform is not None else default_uv,
            self.diffuse_transmission_color_uv_transform if self.diffuse_transmission_color_uv_transform is not None else default_uv,
        )

    def effective_uv_sets(self) -> tuple[int, ...]:
        return (
            self.base_uv_set,
            self.metallic_roughness_uv_set,
            self.normal_uv_set,
            self.emissive_uv_set,
            self.occlusion_uv_set,
            self.clearcoat_uv_set,
            self.clearcoat_roughness_uv_set,
            self.clearcoat_normal_uv_set,
            self.transmission_uv_set,
            self.sheen_color_uv_set,
            self.sheen_roughness_uv_set,
            self.specular_color_uv_set,
            self.specular_uv_set,
            self.thickness_uv_set,
            self.iridescence_uv_set,
            self.iridescence_thickness_uv_set,
            self.anisotropy_uv_set,
            self.diffuse_transmission_uv_set,
            self.diffuse_transmission_color_uv_set,
        )

    def linear_rgb(self):
        return _hex_to_linear_rgb(self.color)

    def emissive_linear_rgb(self):
        if self.emissive_strength <= 0.0:
            return np.zeros(3, dtype=float)
        if self.emissive_color is not None:
            return np.asarray(self.emissive_color, dtype=float) * float(self.emissive_strength)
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




def _validate_strict_vec3(value, name: str) -> np.ndarray:
    if isinstance(value, (str, bytes)) or not hasattr(value, "__len__") or len(value) != 3:
        raise ValueError(f"{name} requires three finite numbers")
    out = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float, np.floating, np.integer)):
            raise ValueError(f"{name} requires three finite numbers")
        fval = float(item)
        if not math.isfinite(fval):
            raise ValueError(f"{name} requires three finite numbers")
        out.append(fval)
    return np.array(out, dtype=float)


def _rotation_and_scale_matrices(rotation, scale) -> tuple[np.ndarray, np.ndarray]:
    angles = np.radians(_validate_strict_vec3(rotation, "rotation"))
    sx, sy, sz = np.sin(angles)
    cx, cy, cz = np.cos(angles)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    if isinstance(scale, bool):
        raise ValueError("scale must be finite and positive")
    if np.isscalar(scale):
        if not isinstance(scale, (int, float, np.floating, np.integer)) or not math.isfinite(float(scale)) or float(scale) <= 0.0:
            raise ValueError("scale must be finite and positive")
        sizes = np.full(3, float(scale), dtype=float)
    else:
        sizes = _validate_strict_vec3(scale, "scale")
        if np.any(sizes <= 0.0):
            raise ValueError("scale must be finite and positive")
    return rz @ ry @ rx, sizes


@dataclass(frozen=True)
class PunctualLight:
    """glTF 2.0 KHR_lights_punctual directional, point, or spot light.

    Note: `direction` is the light propagation (emission) unit vector from the
    light source toward illuminated surfaces (matching glTF 2.0 KHR_lights_punctual).
    """
    type: str = "point"
    position: tuple[float, float, float] = (0.0, 0.0, 2.0)
    direction: tuple[float, float, float] = (0.0, 0.0, -1.0)
    color: tuple[float, float, float] | str = (1.0, 1.0, 1.0)
    intensity: float = 1.0
    range: float | None = None
    inner_cone_angle: float = 0.0
    outer_cone_angle: float = math.pi / 4.0
    name: str = ""

    def __post_init__(self):
        if not isinstance(self.type, str) or self.type.strip().lower() not in _VALID_LIGHT_TYPES:
            raise ValueError(f"PunctualLight.type must be one of {sorted(_VALID_LIGHT_TYPES)}")
        ltype = self.type.strip().lower()
        pos = _validate_strict_vec3(self.position, "PunctualLight.position")
        raw_dir = _validate_strict_vec3(self.direction, "PunctualLight.direction")
        dir_len = float(np.linalg.norm(raw_dir))
        if not math.isfinite(dir_len) or dir_len < 1e-9:
            raise ValueError("PunctualLight.direction must have nonzero length")
        unit_dir = raw_dir / dir_len

        if isinstance(self.color, str):
            _validate_hex_rgb(self.color, "PunctualLight.color")
            lin_col = _hex_to_linear_rgb(self.color)
        else:
            lin_col = _validate_strict_vec3(self.color, "PunctualLight.color")
            if (lin_col < 0.0).any():
                raise ValueError("PunctualLight.color components must be nonnegative")

        if isinstance(self.intensity, bool) or not isinstance(self.intensity, (int, float, np.floating, np.integer)):
            raise ValueError("PunctualLight.intensity must be finite and nonnegative")
        inten = float(self.intensity)
        if not math.isfinite(inten) or inten < 0.0:
            raise ValueError("PunctualLight.intensity must be finite and nonnegative")

        rng = None
        if self.range is not None:
            if isinstance(self.range, bool) or not isinstance(self.range, (int, float, np.floating, np.integer)):
                raise ValueError("PunctualLight.range must be None or a positive finite number")
            rng = float(self.range)
            if not math.isfinite(rng) or rng <= 0.0:
                raise ValueError("PunctualLight.range must be None or a positive finite number")

        for ang_val, ang_label in ((self.inner_cone_angle, "inner_cone_angle"), (self.outer_cone_angle, "outer_cone_angle")):
            if isinstance(ang_val, bool) or not isinstance(ang_val, (int, float, np.floating, np.integer)) or not math.isfinite(float(ang_val)):
                raise ValueError(f"PunctualLight.{ang_label} must be a finite angle in radians")
        inner = float(self.inner_cone_angle)
        outer = float(self.outer_cone_angle)
        half_pi = math.pi / 2.0
        if inner < 0.0 or outer > half_pi + 1e-7 or inner >= outer:
            raise ValueError("PunctualLight cone angles must satisfy 0 <= inner_cone_angle < outer_cone_angle <= pi/2")
        outer = min(outer, half_pi)

        if not isinstance(self.name, str):
            raise ValueError("PunctualLight.name must be a string")

        object.__setattr__(self, "type", ltype)
        object.__setattr__(self, "position", (float(pos[0]), float(pos[1]), float(pos[2])))
        object.__setattr__(self, "direction", (float(unit_dir[0]), float(unit_dir[1]), float(unit_dir[2])))
        object.__setattr__(self, "color", (float(lin_col[0]), float(lin_col[1]), float(lin_col[2])))
        object.__setattr__(self, "intensity", inten)
        object.__setattr__(self, "range", rng)
        object.__setattr__(self, "inner_cone_angle", inner)
        object.__setattr__(self, "outer_cone_angle", outer)

    @classmethod
    def directional(
        cls,
        direction=(0.0, 0.0, -1.0),
        *,
        color=(1.0, 1.0, 1.0),
        intensity: float = 1.0,
        name: str = "",
    ) -> "PunctualLight":
        return cls(type="directional", direction=direction, color=color, intensity=intensity, name=name)

    @classmethod
    def point(
        cls,
        position=(0.0, 0.0, 2.0),
        *,
        color=(1.0, 1.0, 1.0),
        intensity: float = 1.0,
        range: float | None = None,
        name: str = "",
    ) -> "PunctualLight":
        return cls(type="point", position=position, color=color, intensity=intensity, range=range, name=name)

    @classmethod
    def spot(
        cls,
        position=(0.0, 0.0, 2.0),
        direction=(0.0, 0.0, -1.0),
        *,
        color=(1.0, 1.0, 1.0),
        intensity: float = 1.0,
        range: float | None = None,
        inner_cone_angle: float = 0.0,
        outer_cone_angle: float = math.pi / 4.0,
        name: str = "",
    ) -> "PunctualLight":
        return cls(
            type="spot",
            position=position,
            direction=direction,
            color=color,
            intensity=intensity,
            range=range,
            inner_cone_angle=inner_cone_angle,
            outer_cone_angle=outer_cone_angle,
            name=name,
        )

    def spot_scale_offset(self) -> tuple[float, float]:
        if self.type != "spot":
            return (0.0, 0.0)
        cos_inner = math.cos(self.inner_cone_angle)
        cos_outer = math.cos(self.outer_cone_angle)
        angle_scale = 1.0 / max(1e-4, cos_inner - cos_outer)
        angle_offset = -cos_outer * angle_scale
        return (angle_scale, angle_offset)

    def transformed(self, position=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1)) -> "PunctualLight":
        rot, sizes = _rotation_and_scale_matrices(rotation, scale)
        offset = _validate_strict_vec3(position, "position")
        linear = rot @ np.diag(sizes)
        new_pos = linear @ np.asarray(self.position, dtype=float) + offset
        raw_dir = linear @ np.asarray(self.direction, dtype=float)
        dir_norm = float(np.linalg.norm(raw_dir))
        if not math.isfinite(dir_norm) or dir_norm < 1e-12:
            raise ValueError("transformed PunctualLight direction is degenerate")
        new_dir = raw_dir / dir_norm
        new_range = None
        if self.range is not None:
            new_range = float(self.range) * float(np.mean(sizes))
        return PunctualLight(
            type=self.type,
            position=tuple(float(c) for c in new_pos),
            direction=tuple(float(c) for c in new_dir),
            color=self.color,
            intensity=self.intensity,
            range=new_range,
            inner_cone_angle=self.inner_cone_angle,
            outer_cone_angle=self.outer_cone_angle,
            name=self.name,
        )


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
    bloom_strength: float = 0.0
    bloom_threshold: float = 1.0
    bloom_knee: float = 0.5
    bloom_radius: float = 0.85
    lights: list[PunctualLight] = field(default_factory=list)
    objects: list = field(default_factory=list, init=False)

    def __post_init__(self):
        for bval, blabel in (
            (self.bloom_strength, "bloom_strength"),
            (self.bloom_threshold, "bloom_threshold"),
            (self.bloom_knee, "bloom_knee"),
        ):
            if isinstance(bval, bool) or not isinstance(bval, (int, float)) or not math.isfinite(float(bval)) or float(bval) < 0.0:
                raise ValueError(f"Scene.{blabel} must be finite and nonnegative")
            setattr(self, blabel, float(bval))
        if isinstance(self.bloom_radius, bool) or not isinstance(self.bloom_radius, (int, float)) or not math.isfinite(float(self.bloom_radius)) or not (0.0 <= float(self.bloom_radius) <= 1.5):
            raise ValueError("Scene.bloom_radius must be finite and lie in [0.0, 1.5]")
        self.bloom_radius = float(self.bloom_radius)
        if isinstance(self.lights, (str, bytes)) or not hasattr(self.lights, "__iter__"):
            raise TypeError("Scene.lights must be a sequence of PunctualLight instances")
        parsed_lights = list(self.lights)
        if len(parsed_lights) > MAX_PUNCTUAL_LIGHTS:
            raise ValueError(f"Scene supports at most {MAX_PUNCTUAL_LIGHTS} punctual lights (got {len(parsed_lights)})")
        for item in parsed_lights:
            if not isinstance(item, PunctualLight):
                raise TypeError("Scene.lights items must be PunctualLight instances")
        self.lights = parsed_lights

    def add_light(self, light: PunctualLight) -> PunctualLight:
        if not isinstance(light, PunctualLight):
            raise TypeError("add_light requires a PunctualLight")
        if len(self.lights) >= MAX_PUNCTUAL_LIGHTS:
            raise ValueError(f"Scene supports at most {MAX_PUNCTUAL_LIGHTS} punctual lights")
        self.lights.append(light)
        return light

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

    def add_asset(self, parts, position=(0,0,0), rotation=(0,0,0), scale=(1,1,1), casts_shadow=True, *, include_lights=True):
        """Add a list of (Mesh, Material) pairs (and any attached KHR_lights_punctual lights) returned by load_glb."""
        if not isinstance(include_lights, bool):
            raise ValueError("include_lights must be a bool")
        asset_lights = list(getattr(parts, "lights", ())) if include_lights else []
        for l_item in asset_lights:
            if not isinstance(l_item, PunctualLight):
                raise TypeError("parts.lights items must be PunctualLight instances")
        if len(self.lights) + len(asset_lights) > MAX_PUNCTUAL_LIGHTS:
            raise ValueError(
                f"Adding {len(asset_lights)} punctual lights exceeds Scene limit {MAX_PUNCTUAL_LIGHTS} (current: {len(self.lights)})"
            )
        transformed_lights = [
            l_item.transformed(position=position, rotation=rotation, scale=scale)
            for l_item in asset_lights
        ]
        added = []
        for mesh, mat in parts:
            added.append(self.add(mesh, mat, position=position, rotation=rotation, scale=scale, casts_shadow=casts_shadow))
        for tl in transformed_lights:
            self.add_light(tl)
        return added
