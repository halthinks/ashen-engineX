# Modified in 2026 by halthinks (ashen-engineX 0.2.9) from Ashen Core 0.1.0rc6:
# added headless Linux EGL/X11/OSMesa context selection, device_index, VEC4 tangent attributes, KHR_materials_ior/transmission opaque-grab refraction, KHR_materials_sheen/specular 16-sampler RGBA packing, PBR/texture/UVTransform/EnvironmentMap/PunctualLight bindings, and matrix/lifecycle hardening.
"""Offscreen OpenGL pipeline. All targets belong to one Renderer."""
from contextlib import ExitStack
from importlib.resources import files
from itertools import product
import math
import os
import sys

import moderngl as gl
import numpy as np
from PIL import Image

from .scene import MAX_PUNCTUAL_LIGHTS, Camera, EnvironmentMap, PunctualLight, Scene, TextureMap, unit, vector, view_matrix

_VALID_BACKENDS = frozenset({"auto", "default", "egl", "x11", "osmesa", "wgl", "cgl", "metal", "headless"})
_VERTEX_FORMAT = "3f 3f 2f 2f 4f 3f 3f 1f 2f 3f"
_VERTEX_ATTRS = ("point", "normal", "uv", "uv1", "tangent", "pigment", "finish", "mirror", "coat", "glow")
_IDENTITY_UV_PACKED = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def _is_strict_pos_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x > 0


def _parse_device_index(device_index):
    if device_index is None:
        raw = os.environ.get("ASHEN_GL_DEVICE_INDEX")
        if raw is None or raw == "":
            return None
        device_index = raw
    if isinstance(device_index, bool):
        raise ValueError(f"invalid device_index: {device_index!r}")
    try:
        idx = int(device_index)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid device_index: {device_index!r}") from exc
    if idx < 0:
        raise ValueError("device_index must be non-negative")
    return idx


def _create_context(require=330, backend=None, device_index=None):
    """Create a standalone ModernGL context across Linux (headless EGL/OSMesa/X11), Windows, and macOS."""
    requested = (backend or os.environ.get("ASHEN_GL_BACKEND") or "").strip().lower()
    if requested and requested not in _VALID_BACKENDS:
        raise ValueError(f"unsupported GL backend {requested!r}; expected one of {sorted(_VALID_BACKENDS)}")
    idx = _parse_device_index(device_index)

    def _try(name):
        if name == "metal":
            from .metal_backend import MetalContext
            return MetalContext(), "metal"
        kwargs = {"require": require}
        # glcontext selects X11/GLX on Linux and native Apple CGL on macOS when backend is omitted.
        if name and name not in ("default", "x11", "cgl"):
            kwargs["backend"] = name
        if name == "egl" and idx is not None:
            kwargs["device_index"] = idx
        label = "cgl" if (name == "cgl" or (sys.platform == "darwin" and name in ("", "default"))) else (name or "default")
        return gl.create_standalone_context(**kwargs), label

    if requested and requested != "auto":
        return _try(requested)

    if sys.platform == "darwin":
        return _try("cgl")

    if not sys.platform.startswith("linux"):
        return _try("default")

    candidates = ["egl"]
    if os.environ.get("DISPLAY"):
        candidates.append("x11")
    candidates.append("osmesa")

    errors = []
    for candidate in candidates:
        try:
            return _try(candidate)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{candidate}: {exc}")

    detail = "; ".join(errors)
    raise RuntimeError(
        "Failed to create an OpenGL 3.3 standalone context on Linux "
        f"(tried {', '.join(candidates)}: {detail}). "
        "Install EGL/OpenGL runtime libraries (e.g. libegl1 libgl1 libgles2 libgl1-mesa-dri) "
        "or set ASHEN_GL_BACKEND=egl|x11|osmesa."
    )


def _matrix(program, name, value):
    program[name].write(np.asarray(value.T, dtype='f4').tobytes())


_ALPHA_MODE_IDS = {"OPAQUE": 0, "MASK": 1, "BLEND": 2}
_LIGHT_TYPE_IDS = {"directional": 0.0, "point": 1.0, "spot": 2.0}
_ZERO_VEC4 = (0.0, 0.0, 0.0, 0.0)
_MAX_SORTED_BLEND_TRIS = 250_000


_CLIP_PLANES = (
    (1.0, 0.0, 0.0, 0.99999),
    (-1.0, 0.0, 0.0, 0.99999),
    (0.0, 1.0, 0.0, 0.99999),
    (0.0, -1.0, 0.0, 0.99999),
    (0.0, 0.0, 1.0, 0.99999),
    (0.0, 0.0, -1.0, 0.99999),
)


def _clip_vertices_to_frustum(vertices: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Pre-clip straddling triangles in homogeneous clip space for software GL rasterizers."""
    n_tris = len(vertices) // 3
    if n_tris == 0:
        return vertices
    pts64 = vertices[:, :3].astype(np.float64)
    m64 = np.asarray(matrix, dtype=np.float64)
    clip = pts64 @ m64[:, :3].T + m64[:, 3]
    tri_clip = clip.reshape(n_tris, 3, 4)
    w = tri_clip[:, :, 3]
    margin_w = w * 0.99999
    inside = (
        np.all(w > 1e-6, axis=1)
        & np.all(np.abs(tri_clip[:, :, 0]) <= margin_w, axis=1)
        & np.all(np.abs(tri_clip[:, :, 1]) <= margin_w, axis=1)
        & np.all(np.abs(tri_clip[:, :, 2]) <= margin_w, axis=1)
    )
    if np.all(inside):
        return vertices
    outside = (
        np.all(margin_w + tri_clip[:, :, 0] < 0.0, axis=1)
        | np.all(margin_w - tri_clip[:, :, 0] < 0.0, axis=1)
        | np.all(margin_w + tri_clip[:, :, 1] < 0.0, axis=1)
        | np.all(margin_w - tri_clip[:, :, 1] < 0.0, axis=1)
        | np.all(margin_w + tri_clip[:, :, 2] < 0.0, axis=1)
        | np.all(margin_w - tri_clip[:, :, 2] < 0.0, axis=1)
    )
    cols = vertices.shape[1]
    tris_f4 = vertices.reshape(n_tris, 3, cols)
    kept_inside = tris_f4[inside]
    straddle_idx = np.flatnonzero(~inside & ~outside)
    clipped_tris = []
    if len(straddle_idx):
        tris64 = vertices.astype(np.float64).reshape(n_tris, 3, cols)
        for tid in straddle_idx:
            poly = [(tris64[tid, k], tri_clip[tid, k]) for k in range(3)]
            for px, py, pz, pw in _CLIP_PLANES:
                if len(poly) < 3:
                    poly = []
                    break
                nxt = []
                plen = len(poly)
                for i in range(plen):
                    v1, c1 = poly[i]
                    v2, c2 = poly[(i + 1) % plen]
                    d1 = px * c1[0] + py * c1[1] + pz * c1[2] + pw * c1[3]
                    d2 = px * c2[0] + py * c2[1] + pz * c2[2] + pw * c2[3]
                    if d1 >= 0.0:
                        nxt.append((v1, c1))
                    if (d1 >= 0.0) != (d2 >= 0.0):
                        denom = d1 - d2
                        alpha = 0.5 if abs(denom) < 1e-15 else min(max(d1 / denom, 0.0), 1.0)
                        vm = v1 + alpha * (v2 - v1)
                        nlen = float(np.linalg.norm(vm[3:6]))
                        if nlen > 1e-12:
                            vm[3:6] /= nlen
                        if cols >= 14 and abs(vm[13]) >= 0.5:
                            tlen = float(np.linalg.norm(vm[10:13]))
                            if tlen > 1e-12:
                                vm[10:13] /= tlen
                        cm = c1 + alpha * (c2 - c1)
                        nxt.append((vm, cm))
                poly = nxt
            for i in range(1, len(poly) - 1):
                clipped_tris.append(np.stack((poly[0][0], poly[i][0], poly[i + 1][0]), axis=0).astype("f4"))
    parts = []
    if len(kept_inside):
        parts.append(kept_inside.reshape(-1, cols))
    if clipped_tris:
        parts.append(np.concatenate(clipped_tris, axis=0))
    if not parts:
        return np.empty((0, cols), dtype="f4")
    return np.ascontiguousarray(np.concatenate(parts, axis=0), dtype="f4")


def _geometry_batches(scene):
    opaque_batches = []
    blend_items = []
    solid_casters = []
    masked_casters = []
    caster_positions = []
    current_key = None
    current_chunks = []

    for item in scene.objects:
        transform = np.asarray(item.transform, dtype=float)
        if transform.shape != (3, 3) or not np.isfinite(transform).all():
            raise ValueError("instance transform must be a finite 3×3 matrix")
        try:
            inv_transform = np.linalg.inv(transform)
        except np.linalg.LinAlgError as exc:
            raise ValueError("instance transform must be invertible") from exc
        if not np.isfinite(inv_transform).all():
            raise ValueError("instance transform inverse overflowed")
        pos = item.mesh.positions @ transform.T + item.position
        if not np.isfinite(pos).all():
            raise ValueError("transformed mesh positions overflowed")
        normals = item.mesh.normals.astype(float) @ inv_transform
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or np.any(norms < 1e-12):
            raise ValueError("transformed mesh normals must be finite and nonzero")
        normals = normals / norms
        uvs = item.mesh.uvs if item.mesh.uvs is not None else np.zeros((len(pos), 2), dtype='f4')
        uvs1 = item.mesh.uvs1 if item.mesh.uvs1 is not None else np.zeros((len(pos), 2), dtype='f4')
        if item.mesh.tangents is not None:
            raw_tan = item.mesh.tangents.astype(float)
            w_col = raw_tan[:, 3]
            active_tan = np.abs(w_col) >= 0.5
            tangents = np.zeros((len(pos), 4), dtype='f4')
            if np.any(active_tan):
                txyz = raw_tan[active_tan, :3] @ transform.T
                tlens = np.linalg.norm(txyz, axis=1, keepdims=True)
                if not np.isfinite(tlens).all() or np.any(tlens < 1e-12):
                    raise ValueError("transformed mesh tangents must be finite and nonzero")
                det_sign = -1.0 if float(np.linalg.det(transform)) < 0.0 else 1.0
                tangents[active_tan, :3] = (txyz / tlens).astype('f4')
                tangents[active_tan, 3] = (np.where(w_col[active_tan] < 0.0, -1.0, 1.0) * det_sign).astype('f4')
        else:
            tangents = np.zeros((len(pos), 4), dtype='f4')
        mat = item.material
        attrs = np.r_[
            mat.linear_rgb(),
            mat.roughness,
            mat.metallic,
            mat.grain,
            mat.reflection,
            mat.clearcoat,
            mat.clearcoat_roughness,
            mat.emissive_linear_rgb(),
        ]
        chunk = np.column_stack((pos, normals, uvs, uvs1, tangents, np.broadcast_to(attrs, (len(pos), 12)))).astype('f4')
        mode_id = _ALPHA_MODE_IDS[mat.alpha_mode]
        eff_alpha = 1.0 if mode_id == 0 else float(mat.alpha)
        eff_cutoff = float(mat.alpha_cutoff) if mode_id == 1 else 0.0
        trans_factor = float(mat.transmission)
        ior_val = float(mat.ior)
        f0_val = float(mat.dielectric_f0())
        inst_vol_scale = float(abs(np.linalg.det(transform)) ** (1.0 / 3.0))
        eff_thickness = float(mat.thickness) * inst_vol_scale
        vol_atten = mat.volume_attenuation_coeff()
        slot_texs = (
            mat.base_texture,
            mat.metallic_roughness_texture,
            mat.normal_texture,
            mat.emissive_texture,
            mat.occlusion_texture,
            mat.clearcoat_texture,
            mat.clearcoat_roughness_texture,
            mat.clearcoat_normal_texture,
            mat.transmission_texture,
            mat.sheen_color_texture,
            mat.sheen_roughness_texture,
            mat.specular_color_texture,
            mat.specular_texture,
            mat.thickness_texture,
            mat.iridescence_texture,
            mat.iridescence_thickness_texture,
            mat.anisotropy_texture,
            mat.diffuse_transmission_texture,
            mat.diffuse_transmission_color_texture,
        )
        eff_uvs = mat.effective_uv_transforms()
        eff_sets = mat.effective_uv_sets()
        packed_uvs = tuple(
            u.packed() if t is not None else _IDENTITY_UV_PACKED
            for u, t in zip(eff_uvs, slot_texs)
        )
        active_uv_sets = tuple(
            int(s) if t is not None else 0
            for s, t in zip(eff_sets, slot_texs)
        )
        tex_key = (
            slot_texs,
            float(mat.normal_scale) if mat.normal_texture is not None else 1.0,
            float(mat.clearcoat_normal_scale) if mat.clearcoat_normal_texture is not None else 1.0,
            float(mat.occlusion_strength) if mat.occlusion_texture is not None else 1.0,
            mode_id,
            eff_alpha,
            eff_cutoff,
            ior_val,
            f0_val,
            trans_factor,
            packed_uvs,
            active_uv_sets,
            tuple(float(c) for c in mat.sheen_color),
            float(mat.sheen_roughness),
            float(mat.specular),
            tuple(float(c) for c in mat.specular_color),
            eff_thickness,
            vol_atten,
            int(mat.unlit),
            float(mat.iridescence),
            float(mat.iridescence_ior),
            (float(mat.iridescence_thickness_min), float(mat.iridescence_thickness_max)),
            float(mat.anisotropy),
            (float(math.cos(mat.anisotropy_rotation)), float(math.sin(mat.anisotropy_rotation))),
            float(mat.dispersion),
            float(mat.diffuse_transmission),
            tuple(float(c) for c in mat.diffuse_transmission_color),
        )
        is_transmissive = (not mat.unlit) and trans_factor > 0.0 and float(mat.metallic) < 1.0 and ior_val != 0.0
        if mode_id == 2 or is_transmissive:
            centroid = pos.mean(axis=0).astype('f8')
            blend_items.append((chunk, tex_key, centroid))
        else:
            if current_chunks and tex_key != current_key:
                opaque_batches.append((np.concatenate(current_chunks), current_key))
                current_chunks = [chunk]
                current_key = tex_key
            else:
                current_chunks.append(chunk)
                current_key = tex_key

        if item.casts_shadow:
            pos_f4 = pos.astype('f4')
            uv_f4 = (uvs1 if mat.base_uv_set == 1 else uvs).astype('f4')
            base_packed = packed_uvs[0]
            shadow_opacity = 1.0 - trans_factor * (1.0 - float(mat.metallic)) if ior_val != 0.0 else 1.0
            if mode_id == 0:
                if shadow_opacity >= 0.35:
                    solid_casters.append(np.column_stack((pos_f4, uv_f4)))
                    caster_positions.append(pos_f4)
            elif mode_id == 1:
                if mat.base_texture is None:
                    if eff_alpha >= eff_cutoff:
                        solid_casters.append(np.column_stack((pos_f4, uv_f4)))
                        caster_positions.append(pos_f4)
                elif eff_alpha > 0.0:
                    masked_casters.append((np.column_stack((pos_f4, uv_f4)), mat.base_texture, eff_alpha, eff_cutoff, base_packed))
                    caster_positions.append(pos_f4)
            else:
                if mat.base_texture is None:
                    if eff_alpha >= 0.75:
                        solid_casters.append(np.column_stack((pos_f4, uv_f4)))
                        caster_positions.append(pos_f4)
                elif eff_alpha > 0.0:
                    masked_casters.append((np.column_stack((pos_f4, uv_f4)), mat.base_texture, eff_alpha, 0.75, base_packed))
                    caster_positions.append(pos_f4)

    if current_chunks:
        opaque_batches.append((np.concatenate(current_chunks), current_key))
    solid_arr = np.concatenate(solid_casters) if solid_casters else None
    all_caster_pos = np.concatenate(caster_positions) if caster_positions else None
    return opaque_batches, blend_items, solid_arr, masked_casters, all_caster_pos


def _geometry(scene):
    opaque_batches, blend_items, _, _, all_caster_pos = _geometry_batches(scene)
    parts = [b[0] for b in opaque_batches] + [b[0] for b in blend_items]
    vertices = np.concatenate(parts) if parts else None
    return vertices, all_caster_pos


def _sun_matrix(positions, direction):
    if positions is None:
        return np.eye(4)
    pos64 = np.asarray(positions, dtype=float)
    if not np.isfinite(pos64).all():
        raise ValueError("shadow caster positions must be finite")
    low, high = pos64.min(axis=0), pos64.max(axis=0)
    centre = (low + high) / 2
    span = max(float(np.linalg.norm(high - low)), 1.0)
    view = view_matrix(centre + direction * (span + 1), centre)
    corners = np.array(list(product(*zip(low, high))))
    light_space = corners @ view[:3, :3].T + view[:3, 3]
    lower, upper = light_space.min(0), light_space.max(0)
    pad = np.maximum(np.maximum(0.12, span * 0.025), np.abs(centre) * 1e-6)
    lower = lower - pad
    upper = upper + pad
    extent = np.maximum(upper - lower, 1e-3)
    proj = np.eye(4)
    proj[0, 0], proj[1, 1], proj[2, 2] = np.array([2., 2., -2.]) / extent
    proj[:3, 3] = -(upper + lower) / extent * np.array([1, 1, -1])
    out = proj @ view
    return out if np.isfinite(out).all() else np.eye(4)


class Renderer:
    def __init__(self, width=1280, height=720, shadow_size=1536, samples=4, *, backend=None, device_index=None):
        if not all(_is_strict_pos_int(x) for x in (width, height, shadow_size)) or isinstance(samples, bool) or samples not in (1, 2, 4):
            raise ValueError("positive integer dimensions and samples of 1, 2 or 4 required")
        self.width, self.height = width, height
        self.samples = samples
        self._resources = ExitStack()
        self.backend = None
        self._closed = False
        self.mirror_texture = None
        self.mirror_depth = None
        self.mirror_target = None
        self.grab_texture = None
        self.grab_target = None
        self.hdr_grab_texture = None
        self.hdr_grab_target = None
        self.hdr_resolved_tex = None
        self.hdr_resolved = None
        self.hdr_target = None
        self.bloom_mips = None
        try:
            ctx, used_backend = _create_context(require=330, backend=backend, device_index=device_index)
            self.ctx = self._keep(ctx)
            self.backend = used_backend
            self._needs_frustum_preclip = "Apple Software Renderer" in str(ctx.info.get("GL_RENDERER", ""))
            if max(width, height, shadow_size) > ctx.info["GL_MAX_TEXTURE_SIZE"] or samples > ctx.max_samples and samples != 1:
                raise ValueError("target exceeds device limits; reduce dimensions, samples or shadow size")
            shaders = files("ashen_core").joinpath("shaders")

            def program(stem):
                return self._keep(ctx.program(vertex_shader=shaders.joinpath(stem + '.vert').read_text(),
                                              fragment_shader=shaders.joinpath(stem + '.frag').read_text()))

            self.surface, self.depth, self.sky = program('surface'), program('depth'), program('sky')
            sky_vert_src = shaders.joinpath('sky.vert').read_text()
            self.bloom_down = self._keep(ctx.program(vertex_shader=sky_vert_src, fragment_shader=shaders.joinpath('bloom_down.frag').read_text()))
            self.bloom_up = self._keep(ctx.program(vertex_shader=sky_vert_src, fragment_shader=shaders.joinpath('bloom_up.frag').read_text()))
            self.bloom_composite = self._keep(ctx.program(vertex_shader=sky_vert_src, fragment_shader=shaders.joinpath('bloom_composite.frag').read_text()))
            self.background = self._keep(ctx.vertex_array(self.sky, []))
            self.bloom_down_vao = self._keep(ctx.vertex_array(self.bloom_down, []))
            self.bloom_up_vao = self._keep(ctx.vertex_array(self.bloom_up, []))
            self.bloom_composite_vao = self._keep(ctx.vertex_array(self.bloom_composite, []))
            self.shadow = self._keep(ctx.depth_texture((shadow_size, shadow_size)))
            self.shadow.compare_func = ''
            self.shadow.filter = gl.NEAREST, gl.NEAREST
            self.shadow.repeat_x = self.shadow.repeat_y = False
            self.caster_slope = self._keep(ctx.texture((shadow_size, shadow_size), 2, dtype="f2"))
            self.caster_slope.filter = gl.NEAREST, gl.NEAREST
            self.shadow_target = self._keep(ctx.framebuffer([self.caster_slope], self.shadow))
            self.resolved = self._keep(ctx.simple_framebuffer((width, height), components=4))
            self.target = self.resolved if samples == 1 else self._keep(
                ctx.simple_framebuffer((width, height), components=4, samples=samples))
            self.fallback_texture = self._keep(ctx.texture((1, 1), 3, bytes(3), alignment=1))
            self.white_texture = self._keep(ctx.texture((1, 1), 4, bytes([255, 255, 255, 255]), alignment=1))
        except BaseException:
            self.close()
            raise

    def _keep(self, resource):
        self._resources.callback(resource.release)
        return resource

    def _ensure_hdr_bloom_targets(self):
        if self.hdr_target is not None:
            return
        ctx = self.ctx
        created = []
        try:
            hdr_tex = ctx.texture((self.width, self.height), 4, dtype="f2")
            created.append(hdr_tex)
            hdr_tex.filter = (gl.LINEAR, gl.LINEAR)
            hdr_tex.repeat_x = hdr_tex.repeat_y = False
            if self.samples == 1:
                hdr_depth = ctx.depth_renderbuffer((self.width, self.height))
                created.append(hdr_depth)
                hdr_fbo = ctx.framebuffer([hdr_tex], hdr_depth)
                created.append(hdr_fbo)
                msaa_fbo = hdr_fbo
            else:
                hdr_fbo = ctx.framebuffer([hdr_tex])
                created.append(hdr_fbo)
                msaa_col = ctx.renderbuffer((self.width, self.height), 4, samples=self.samples, dtype="f2")
                created.append(msaa_col)
                msaa_dep = ctx.depth_renderbuffer((self.width, self.height), samples=self.samples)
                created.append(msaa_dep)
                msaa_fbo = ctx.framebuffer([msaa_col], msaa_dep)
                created.append(msaa_fbo)
            mips = []
            for level in range(5):
                mw = max(1, self.width >> (level + 1))
                mh = max(1, self.height >> (level + 1))
                mtex = ctx.texture((mw, mh), 4, dtype="f2")
                created.append(mtex)
                mtex.filter = (gl.LINEAR, gl.LINEAR)
                mtex.repeat_x = mtex.repeat_y = False
                mfbo = ctx.framebuffer([mtex])
                created.append(mfbo)
                mips.append((mw, mh, mtex, mfbo))
        except BaseException:
            for obj in reversed(created):
                obj.release()
            raise
        for obj in created:
            self._keep(obj)
        self.hdr_resolved_tex = hdr_tex
        self.hdr_resolved = hdr_fbo
        self.hdr_target = msaa_fbo
        self.bloom_mips = mips

    def close(self):
        self._closed = True
        self._resources.close()
        self.mirror_target = self.mirror_texture = self.mirror_depth = None
        self.grab_target = self.grab_texture = None
        self.hdr_grab_target = self.hdr_grab_texture = None
        self.hdr_resolved_tex = self.hdr_resolved = self.hdr_target = None
        self.bloom_mips = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def device(self):
        return {key: self.ctx.info[key] for key in ("GL_VENDOR", "GL_RENDERER", "GL_VERSION", "GL_MAX_TEXTURE_SIZE", "GL_MAX_SAMPLES")}

    def render(self, scene: Scene, camera: Camera, *, shadows=True):
        """Return top-down RGB8. Rebuild scene buffers from current instances."""
        self._render_to_resolved(scene, camera, shadows=shadows)
        rgb = self.resolved.read(components=3, alignment=1)
        return np.frombuffer(rgb, dtype='u1').reshape(self.height, self.width, 3)[::-1].copy()

    def _render_to_resolved(self, scene: Scene, camera: Camera, *, shadows=True):
        """Render scene into self.resolved without reading pixels back to CPU memory."""
        if self._closed:
            raise RuntimeError("Renderer is closed")
        if not np.isfinite([scene.ambient, scene.fog, scene.exposure, scene.fill_power]).all() or min(scene.ambient, scene.fog, scene.fill_power) < 0 or scene.exposure <= 0:
            raise ValueError("ambient, fog, fill_power must be finite and nonnegative, and exposure must be positive")
        if scene.env_map is not None and not isinstance(scene.env_map, EnvironmentMap):
            raise TypeError("scene.env_map must be an EnvironmentMap or None")
        if isinstance(scene.env_intensity, bool) or not isinstance(scene.env_intensity, (int, float)) or not math.isfinite(float(scene.env_intensity)) or float(scene.env_intensity) < 0.0:
            raise ValueError("scene.env_intensity must be finite and nonnegative")
        if isinstance(scene.env_rotation, bool) or not isinstance(scene.env_rotation, (int, float)) or not math.isfinite(float(scene.env_rotation)):
            raise ValueError("scene.env_rotation must be finite")
        if not isinstance(scene.env_background, bool):
            raise ValueError("scene.env_background must be a bool")
        for bval, blabel in (
            (scene.bloom_strength, "bloom_strength"),
            (scene.bloom_threshold, "bloom_threshold"),
            (scene.bloom_knee, "bloom_knee"),
        ):
            if isinstance(bval, bool) or not isinstance(bval, (int, float)) or not math.isfinite(float(bval)) or float(bval) < 0.0:
                raise ValueError(f"scene.{blabel} must be finite and nonnegative")
        if isinstance(scene.bloom_radius, bool) or not isinstance(scene.bloom_radius, (int, float)) or not math.isfinite(float(scene.bloom_radius)) or not (0.0 <= float(scene.bloom_radius) <= 1.5):
            raise ValueError("scene.bloom_radius must be finite and lie in [0.0, 1.5]")
        use_hdr_bloom = float(scene.bloom_strength) > 0.0
        if isinstance(scene.lights, (str, bytes)) or not hasattr(scene.lights, "__iter__"):
            raise TypeError("scene.lights must be a sequence of PunctualLight instances")
        punctual_lights = list(scene.lights)
        if len(punctual_lights) > MAX_PUNCTUAL_LIGHTS:
            raise ValueError(f"Scene supports at most {MAX_PUNCTUAL_LIGHTS} punctual lights (got {len(punctual_lights)})")
        for pl in punctual_lights:
            if not isinstance(pl, PunctualLight):
                raise TypeError("scene.lights items must be PunctualLight instances")

        horizon, zenith = vector(scene.horizon, "horizon"), vector(scene.zenith, "zenith")
        fill_color = vector(scene.fill_color, "fill_color")
        if (horizon < 0).any() or (zenith < 0).any() or (fill_color < 0).any():
            raise ValueError("horizon, zenith and fill_color components must be nonnegative")
        vp = camera.matrix(self.width / self.height)
        direction = unit(scene.sun.direction, "sun direction")
        opaque_batches, blend_items, solid_casters, masked_casters, all_caster_pos = _geometry_batches(scene)
        light = _sun_matrix(all_caster_pos, direction)
        ctx = self.ctx
        max_tex = int(ctx.info["GL_MAX_TEXTURE_SIZE"])
        with ExitStack() as temporary:
            def own(obj):
                temporary.callback(obj.release)
                return obj

            uploaded_textures: dict[TextureMap, gl.Texture] = {}
            packed_rgba_textures: dict[tuple[TextureMap | None, TextureMap | None], gl.Texture] = {}
            packed_channel_textures: dict[tuple, gl.Texture] = {}
            packed_orm_textures: dict[tuple[TextureMap | None, TextureMap | None], gl.Texture] = {}

            def get_gl_texture(tmap: TextureMap | None) -> gl.Texture:
                if tmap is None:
                    return self.white_texture
                cached = uploaded_textures.get(tmap)
                if cached is not None:
                    return cached
                if max(tmap.width, tmap.height) > max_tex:
                    raise ValueError(f"TextureMap ({tmap.width}x{tmap.height}) exceeds GL_MAX_TEXTURE_SIZE ({max_tex})")
                gtex = own(ctx.texture((tmap.width, tmap.height), tmap.channels, tmap.data, alignment=1))
                gtex.repeat_x = gtex.repeat_y = True
                if tmap.width > 1 or tmap.height > 1:
                    gtex.build_mipmaps()
                    gtex.filter = (gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR)
                else:
                    gtex.filter = (gl.LINEAR, gl.LINEAR)
                uploaded_textures[tmap] = gtex
                return gtex

            def get_packed_rgba_texture(rgb_tm: TextureMap | None, alpha_tm: TextureMap | None) -> gl.Texture:
                if rgb_tm is None and alpha_tm is None:
                    return self.white_texture
                pair_key = (rgb_tm, alpha_tm)
                cached_pair = packed_rgba_textures.get(pair_key)
                if cached_pair is not None:
                    return cached_pair
                if rgb_tm is alpha_tm and rgb_tm is not None and rgb_tm.channels == 4:
                    gtex = get_gl_texture(rgb_tm)
                    packed_rgba_textures[pair_key] = gtex
                    return gtex
                w = max(rgb_tm.width if rgb_tm is not None else 1, alpha_tm.width if alpha_tm is not None else 1)
                h = max(rgb_tm.height if rgb_tm is not None else 1, alpha_tm.height if alpha_tm is not None else 1)
                if max(w, h) > max_tex:
                    raise ValueError(f"Packed RGBA TextureMap ({w}x{h}) exceeds GL_MAX_TEXTURE_SIZE ({max_tex})")
                rgba = np.full((h, w, 4), 255, dtype=np.uint8)
                if rgb_tm is not None:
                    rgb_arr = np.frombuffer(rgb_tm.data, dtype=np.uint8).reshape(rgb_tm.height, rgb_tm.width, rgb_tm.channels)[:, :, :3]
                    if (rgb_tm.width, rgb_tm.height) != (w, h):
                        rgb_arr = np.asarray(
                            Image.fromarray(rgb_arr, mode="RGB").resize((w, h), Image.Resampling.BILINEAR),
                            dtype=np.uint8,
                        )
                    rgba[:, :, :3] = rgb_arr
                if alpha_tm is not None and alpha_tm.channels == 4:
                    a_arr = np.frombuffer(alpha_tm.data, dtype=np.uint8).reshape(alpha_tm.height, alpha_tm.width, 4)[:, :, 3]
                    if (alpha_tm.width, alpha_tm.height) != (w, h):
                        a_arr = np.asarray(
                            Image.fromarray(a_arr, mode="L").resize((w, h), Image.Resampling.BILINEAR),
                            dtype=np.uint8,
                        )
                    rgba[:, :, 3] = a_arr
                gtex = own(ctx.texture((w, h), 4, np.ascontiguousarray(rgba).tobytes(), alignment=1))
                gtex.repeat_x = gtex.repeat_y = True
                if w > 1 or h > 1:
                    gtex.build_mipmaps()
                    gtex.filter = (gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR)
                else:
                    gtex.filter = (gl.LINEAR, gl.LINEAR)
                packed_rgba_textures[pair_key] = gtex
                return gtex

            def get_packed_channels_texture(specs: tuple[tuple[TextureMap | None, int], ...]) -> gl.Texture:
                """Pack 3 or 4 independent (TextureMap, source_channel) slots into one RGB8/RGBA8 unit."""
                if all(tm is None for tm, _ in specs):
                    return self.white_texture
                if all(tm is None for tm, _ in specs[2:]):
                    r_tm, r_ch = specs[0]
                    g_tm, g_ch = specs[1]
                    if r_ch == 0 and g_ch == 1:
                        if r_tm is g_tm and r_tm is not None:
                            return get_gl_texture(r_tm)
                        if g_tm is None and r_tm is not None:
                            return get_gl_texture(r_tm)
                        if r_tm is None and g_tm is not None and g_tm.channels >= 2:
                            return get_gl_texture(g_tm)
                cached_ch = packed_channel_textures.get(specs)
                if cached_ch is not None:
                    return cached_ch
                w = max((tm.width for tm, _ in specs if tm is not None), default=1)
                h = max((tm.height for tm, _ in specs if tm is not None), default=1)
                if max(w, h) > max_tex:
                    raise ValueError(f"Packed channel TextureMap ({w}x{h}) exceeds GL_MAX_TEXTURE_SIZE ({max_tex})")
                n_ch = len(specs)
                out_buf = np.full((h, w, n_ch), 255, dtype=np.uint8)
                for dst_ch, (tm, src_ch) in enumerate(specs):
                    if tm is not None and src_ch < tm.channels:
                        ch_arr = np.frombuffer(tm.data, dtype=np.uint8).reshape(tm.height, tm.width, tm.channels)[:, :, src_ch]
                        if (tm.width, tm.height) != (w, h):
                            ch_arr = np.asarray(
                                Image.fromarray(ch_arr, mode="L").resize((w, h), Image.Resampling.BILINEAR),
                                dtype=np.uint8,
                            )
                        out_buf[:, :, dst_ch] = ch_arr
                gtex = own(ctx.texture((w, h), n_ch, np.ascontiguousarray(out_buf).tobytes(), alignment=1))
                gtex.repeat_x = gtex.repeat_y = True
                if w > 1 or h > 1:
                    gtex.build_mipmaps()
                    gtex.filter = (gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR)
                else:
                    gtex.filter = (gl.LINEAR, gl.LINEAR)
                packed_channel_textures[specs] = gtex
                return gtex

            def get_packed_orm_texture(occ_tm: TextureMap | None, mr_tm: TextureMap | None) -> gl.Texture:
                """Pack standard Khronos ORM (.r=occlusion, .g=roughness, .b=metallic) into unit 4."""
                if occ_tm is None and mr_tm is None:
                    return self.white_texture
                if occ_tm is None or occ_tm is mr_tm:
                    return get_gl_texture(mr_tm)
                if mr_tm is None:
                    return get_gl_texture(occ_tm)
                pair_key = (occ_tm, mr_tm)
                cached_orm = packed_orm_textures.get(pair_key)
                if cached_orm is not None:
                    return cached_orm
                w = max(occ_tm.width, mr_tm.width)
                h = max(occ_tm.height, mr_tm.height)
                if max(w, h) > max_tex:
                    raise ValueError(f"Packed ORM TextureMap ({w}x{h}) exceeds GL_MAX_TEXTURE_SIZE ({max_tex})")
                rgb = np.full((h, w, 3), 255, dtype=np.uint8)
                occ_arr = np.frombuffer(occ_tm.data, dtype=np.uint8).reshape(occ_tm.height, occ_tm.width, occ_tm.channels)[:, :, 0]
                if (occ_tm.width, occ_tm.height) != (w, h):
                    occ_arr = np.asarray(
                        Image.fromarray(occ_arr, mode="L").resize((w, h), Image.Resampling.BILINEAR),
                        dtype=np.uint8,
                    )
                mr_arr = np.frombuffer(mr_tm.data, dtype=np.uint8).reshape(mr_tm.height, mr_tm.width, mr_tm.channels)[:, :, :3]
                if (mr_tm.width, mr_tm.height) != (w, h):
                    mr_arr = np.asarray(
                        Image.fromarray(mr_arr, mode="RGB").resize((w, h), Image.Resampling.BILINEAR),
                        dtype=np.uint8,
                    )
                rgb[:, :, 0] = occ_arr
                rgb[:, :, 1] = mr_arr[:, :, 1]
                rgb[:, :, 2] = mr_arr[:, :, 2]
                gtex = own(ctx.texture((w, h), 3, np.ascontiguousarray(rgb).tobytes(), alignment=1))
                gtex.repeat_x = gtex.repeat_y = True
                if w > 1 or h > 1:
                    gtex.build_mipmaps()
                    gtex.filter = (gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR)
                else:
                    gtex.filter = (gl.LINEAR, gl.LINEAR)
                packed_orm_textures[pair_key] = gtex
                return gtex

            env_gl_tex = self.white_texture
            env_max_mip = 0.0
            has_env = 0
            if scene.env_map is not None:
                emap = scene.env_map
                if max(emap.width, emap.height) > max_tex:
                    raise ValueError(f"EnvironmentMap ({emap.width}x{emap.height}) exceeds GL_MAX_TEXTURE_SIZE ({max_tex})")
                env_gl_tex = own(ctx.texture((emap.width, emap.height), 4, emap.to_rgba16f_bytes(), dtype="f2"))
                env_gl_tex.repeat_x = True
                env_gl_tex.repeat_y = False
                if emap.width > 1 or emap.height > 1:
                    env_gl_tex.build_mipmaps()
                    env_gl_tex.filter = (gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR)
                    env_max_mip = float(int(math.floor(math.log2(max(emap.width, emap.height)))))
                else:
                    env_gl_tex.filter = (gl.LINEAR, gl.LINEAR)
                has_env = 1
            env_rot_rad = math.radians(float(scene.env_rotation))
            env_intensity = float(scene.env_intensity)
            use_env_sky = int(has_env == 1 and bool(scene.env_background))

            self.shadow_target.use()
            self.shadow_target.clear(depth=1)
            ctx.enable_only(gl.DEPTH_TEST)
            ctx.depth_mask = True
            if shadows and all_caster_pos is not None:
                _matrix(self.depth, "sun_matrix", light)
                if "base_color_map" in self.depth:
                    self.depth["base_color_map"].value = 3
                if solid_casters is not None:
                    if "mask_mode" in self.depth:
                        self.depth["mask_mode"].value = 0
                    buf = own(ctx.buffer(solid_casters.tobytes()))
                    depth_vao = own(ctx.vertex_array(self.depth, [(buf, "3f 2f", "point", "uv")]))
                    depth_vao.render()
                for m_verts, m_tex, m_alpha, m_cutoff, m_uv_packed in masked_casters:
                    get_gl_texture(m_tex).use(3)
                    if "mask_mode" in self.depth:
                        self.depth["mask_mode"].value = 1
                    if "has_base_tex" in self.depth:
                        self.depth["has_base_tex"].value = int(m_tex is not None)
                    if "base_alpha" in self.depth:
                        self.depth["base_alpha"].value = m_alpha
                    if "alpha_cutoff" in self.depth:
                        self.depth["alpha_cutoff"].value = m_cutoff
                    if "base_uv_mat" in self.depth:
                        self.depth["base_uv_mat"].value = m_uv_packed[:4]
                    if "base_uv_off" in self.depth:
                        self.depth["base_uv_off"].value = m_uv_packed[4:]
                    mbuf = own(ctx.buffer(m_verts.tobytes()))
                    mvao = own(ctx.vertex_array(self.depth, [(mbuf, "3f 2f", "point", "uv")]))
                    mvao.render()

            program = self.surface

            def _bind_state(tex_key):
                (
                    slot_texs, norm_scale, cc_norm_scale, occ_strength,
                    mode_id, eff_alpha, eff_cutoff, ior_val, f0_val, trans_factor,
                    packed_uvs, active_uv_sets, sheen_col, sheen_rough, spec_val, spec_col,
                    eff_thickness, vol_atten, is_unlit, irid_val, irid_ior, irid_thick_range,
                    aniso_val, aniso_rot_cs, disp_val, dt_val, dt_col,
                ) = tex_key
                (
                    base_tm, mr_tm, norm_tm, em_tm, occ_tm,
                    cc_tm, cc_rough_tm, cc_norm_tm, trans_tm,
                    sheen_col_tm, sheen_rough_tm, spec_col_tm, spec_tm,
                    thick_tm, irid_tm, irid_thick_tm, aniso_tm,
                    dt_tm, dt_col_tm,
                ) = slot_texs
                # 16-sampler OpenGL Core hardware ceiling (0..15) across all 14 glTF 2.0 extensions:
                # 3 = base_color_map, 4 = metallic_roughness_map (ORM: R=occ, G=rough, B=metal),
                # 5 = normal_map, 6 = emissive_map, 7 = anisotropy_map (RGB linear: RG=dir, B=strength),
                # 8 = env_map, 9 = clearcoat_map (R=cc, G=cc_rough, B=dt_col.r),
                # 10 = iridescence_map (R=irid, G=irid_thick, B=dt_col.g),
                # 11 = clearcoat_normal_map, 12 = transmission_map (R=trans, G=thickness, B=dt_col.b, A=dt_fac),
                # 13 = scene_grab_map, 14 = sheen_map (RGB=sheen_col, A=sheen_rough),
                # 15 = specular_map (RGB=spec_col, A=spec)
                gl_texs = (
                    get_gl_texture(base_tm),
                    get_packed_orm_texture(occ_tm, mr_tm),
                    get_gl_texture(norm_tm),
                    get_gl_texture(em_tm),
                    get_gl_texture(aniso_tm),
                    get_packed_channels_texture(((cc_tm, 0), (cc_rough_tm, 1), (dt_col_tm, 0))),
                    get_packed_channels_texture(((irid_tm, 0), (irid_thick_tm, 1), (dt_col_tm, 1))),
                    get_gl_texture(cc_norm_tm),
                    get_packed_channels_texture(((trans_tm, 0), (thick_tm, 1), (dt_col_tm, 2), (dt_tm, 3))),
                )
                sheen_gl = get_packed_rgba_texture(sheen_col_tm, sheen_rough_tm)
                spec_gl = get_packed_rgba_texture(spec_col_tm, spec_tm)
                flags = (
                    int(base_tm is not None),
                    int(mr_tm is not None),
                    int(norm_tm is not None),
                    int(em_tm is not None),
                )
                coat_flags = (
                    int(cc_tm is not None),
                    int(cc_rough_tm is not None),
                    int(cc_norm_tm is not None),
                )
                sheen_flags = (
                    int(sheen_col_tm is not None),
                    int(sheen_rough_tm is not None),
                )
                spec_flags = (
                    int(spec_col_tm is not None),
                    int(spec_tm is not None),
                )
                trans_vol_flags = (
                    int(trans_tm is not None),
                    int(thick_tm is not None),
                )
                irid_flags = (
                    int(irid_tm is not None),
                    int(irid_thick_tm is not None),
                )
                dt_flags = (
                    int(dt_tm is not None),
                    int(dt_col_tm is not None),
                )
                has_occ = int(occ_tm is not None)
                has_aniso = int(aniso_tm is not None)
                uv_mats = [p[:4] for p in packed_uvs]
                uv_offs = [p[4:] for p in packed_uvs]
                uv_sets = list(active_uv_sets)
                return (
                    gl_texs, flags, coat_flags, has_occ, trans_vol_flags,
                    norm_scale, cc_norm_scale, occ_strength,
                    mode_id, eff_alpha, eff_cutoff, ior_val, f0_val, trans_factor,
                    uv_mats, uv_offs, uv_sets,
                    sheen_gl, spec_gl, sheen_flags, spec_flags,
                    sheen_col, sheen_rough, spec_val, spec_col,
                    eff_thickness, vol_atten, is_unlit,
                    irid_flags, irid_val, irid_ior, irid_thick_range,
                    has_aniso, aniso_val, aniso_rot_cs, disp_val,
                    dt_flags, dt_val, dt_col,
                )

            opaque_calls = []
            for vertices, tex_key in opaque_batches:
                if self._needs_frustum_preclip:
                    opaque_calls.append((None, vertices, *_bind_state(tex_key)))
                else:
                    buf = own(ctx.buffer(vertices.tobytes()))
                    vao = own(ctx.vertex_array(program, [(buf, _VERTEX_FORMAT, *_VERTEX_ATTRS)]))
                    opaque_calls.append((vao, None, *_bind_state(tex_key)))

            prepared_blends = []
            for vertices, tex_key, centroid in blend_items:
                prepared_blends.append((vertices, centroid, _bind_state(tex_key)))

            reflection = scene.reflection_z is not None
            plane = float(scene.reflection_z) if reflection else 0.0
            if not np.isfinite([plane, scene.surface_time]).all():
                raise ValueError("reflection_z and surface_time must be finite")
            _matrix(program, "sun_matrix", light)
            for name, value in (("light_dir", direction), ("light_color", scene.sun.color), ("horizon", horizon), ("fill_color", fill_color)):
                program[name].value = tuple(value)
            for name, value in (("power", scene.sun.power), ("ambient", scene.ambient), ("fog_density", scene.fog),
                                ("shadows_on", bool(shadows and all_caster_pos is not None)), ("shadow_map", 0),
                                ("mirror_map", 1), ("mirror_enabled", reflection), ("surface_time", scene.surface_time),
                                ("plane_z", plane), ("viewport_px", (self.width, self.height)),
                                ("pbr_enabled", bool(scene.pbr)), ("exposure", float(scene.exposure)),
                                ("fill_power", float(scene.fill_power)),
                                ("base_color_map", 3), ("metallic_roughness_map", 4),
                                ("normal_map", 5), ("emissive_map", 6), ("anisotropy_map", 7),
                                ("env_map", 8), ("clearcoat_map", 9), ("iridescence_map", 10),
                                ("clearcoat_normal_map", 11), ("transmission_map", 12), ("scene_grab_map", 13), ("sheen_map", 14), ("specular_map", 15),
                                ("has_scene_grab", 0), ("grab_max_mip", 0.0),
                                ("has_env_map", has_env), ("env_background_on", use_env_sky),
                                ("env_intensity", env_intensity), ("env_rot_rad", env_rot_rad), ("env_max_mip", env_max_mip),
                                ("punctual_light_count", len(punctual_lights))):
                if name in program:
                    program[name].value = value
            if punctual_lights:
                pad_n = MAX_PUNCTUAL_LIGHTS - len(punctual_lights)
                pos_type_u = []
                dir_range_u = []
                col_scale_u = []
                spot_off_u = []
                for pl in punctual_lights:
                    px, py, pz = pl.position
                    dx, dy, dz = pl.direction
                    cr, cg, cb = pl.color
                    ang_scale, ang_offset = pl.spot_scale_offset()
                    pos_type_u.append((px, py, pz, _LIGHT_TYPE_IDS[pl.type]))
                    dir_range_u.append((dx, dy, dz, float(pl.range) if pl.range is not None else 0.0))
                    col_scale_u.append((cr * pl.intensity, cg * pl.intensity, cb * pl.intensity, ang_scale))
                    spot_off_u.append((ang_offset, 0.0, 0.0, 0.0))
                if pad_n > 0:
                    pad_list = [_ZERO_VEC4] * pad_n
                    pos_type_u.extend(pad_list)
                    dir_range_u.extend(pad_list)
                    col_scale_u.extend(pad_list)
                    spot_off_u.extend(pad_list)
                if "punctual_pos_type" in program:
                    program["punctual_pos_type"].value = pos_type_u
                if "punctual_dir_range" in program:
                    program["punctual_dir_range"].value = dir_range_u
                if "punctual_color_scale" in program:
                    program["punctual_color_scale"].value = col_scale_u
                if "punctual_spot_offset" in program:
                    program["punctual_spot_offset"].value = spot_off_u
            self.shadow.use(0)
            self.caster_slope.use(2)
            program["caster_slope_map"].value = 2
            self.white_texture.use(3)
            self.white_texture.use(4)
            self.white_texture.use(5)
            self.white_texture.use(6)
            self.white_texture.use(7)
            env_gl_tex.use(8)
            self.white_texture.use(9)
            self.white_texture.use(10)
            self.white_texture.use(11)
            self.white_texture.use(12)
            self.fallback_texture.use(13)
            self.white_texture.use(14)
            self.white_texture.use(15)

            any_transmissive_blend = any(st[13] > 0.0 for _, _, st in prepared_blends)

            def _apply_call_uniforms(
                gl_texs, flags, coat_flags, has_occ, trans_vol_flags,
                norm_scale, cc_norm_scale, occ_strength,
                mode_id, eff_alpha, eff_cutoff, ior_val, f0_val, trans_factor,
                uv_mats, uv_offs, uv_sets,
                sheen_gl, spec_gl, sheen_flags, spec_flags,
                sheen_col, sheen_rough, spec_val, spec_col,
                eff_thickness, vol_atten, is_unlit,
                irid_flags, irid_val, irid_ior, irid_thick_range,
                has_aniso, aniso_val, aniso_rot_cs, disp_val,
                dt_flags, dt_val, dt_col,
            ):
                gl_texs[0].use(3)
                gl_texs[1].use(4)
                gl_texs[2].use(5)
                gl_texs[3].use(6)
                gl_texs[4].use(7)
                gl_texs[5].use(9)
                gl_texs[6].use(10)
                gl_texs[7].use(11)
                gl_texs[8].use(12)
                sheen_gl.use(14)
                spec_gl.use(15)
                if "tex_flags" in program:
                    program["tex_flags"].value = flags
                if "coat_tex_flags" in program:
                    program["coat_tex_flags"].value = coat_flags
                if "sheen_tex_flags" in program:
                    program["sheen_tex_flags"].value = sheen_flags
                if "spec_tex_flags" in program:
                    program["spec_tex_flags"].value = spec_flags
                if "has_occlusion_map" in program:
                    program["has_occlusion_map"].value = has_occ
                if "has_anisotropy_map" in program:
                    program["has_anisotropy_map"].value = has_aniso
                if "trans_vol_tex_flags" in program:
                    program["trans_vol_tex_flags"].value = trans_vol_flags
                if "irid_tex_flags" in program:
                    program["irid_tex_flags"].value = irid_flags
                if "normal_scale" in program:
                    program["normal_scale"].value = norm_scale
                if "clearcoat_normal_scale" in program:
                    program["clearcoat_normal_scale"].value = cc_norm_scale
                if "occlusion_strength" in program:
                    program["occlusion_strength"].value = occ_strength
                if "alpha_mode" in program:
                    program["alpha_mode"].value = mode_id
                if "base_alpha" in program:
                    program["base_alpha"].value = eff_alpha
                if "alpha_cutoff" in program:
                    program["alpha_cutoff"].value = eff_cutoff
                if "ior_value" in program:
                    program["ior_value"].value = ior_val
                if "dielectric_f0" in program:
                    program["dielectric_f0"].value = f0_val
                if "transmission_factor" in program:
                    program["transmission_factor"].value = trans_factor
                if "sheen_color_factor" in program:
                    program["sheen_color_factor"].value = sheen_col
                if "sheen_roughness_factor" in program:
                    program["sheen_roughness_factor"].value = sheen_rough
                if "specular_factor" in program:
                    program["specular_factor"].value = spec_val
                if "specular_color_factor" in program:
                    program["specular_color_factor"].value = spec_col
                if "thickness_factor" in program:
                    program["thickness_factor"].value = eff_thickness
                if "volume_attenuation" in program:
                    program["volume_attenuation"].value = vol_atten
                if "is_unlit" in program:
                    program["is_unlit"].value = is_unlit
                if "iridescence_factor" in program:
                    program["iridescence_factor"].value = irid_val
                if "iridescence_ior" in program:
                    program["iridescence_ior"].value = irid_ior
                if "iridescence_thickness_range" in program:
                    program["iridescence_thickness_range"].value = irid_thick_range
                if "anisotropy_strength" in program:
                    program["anisotropy_strength"].value = aniso_val
                if "anisotropy_rotation_cs" in program:
                    program["anisotropy_rotation_cs"].value = aniso_rot_cs
                if "dispersion_factor" in program:
                    program["dispersion_factor"].value = disp_val
                if "dt_tex_flags" in program:
                    program["dt_tex_flags"].value = dt_flags
                if "diffuse_transmission_factor" in program:
                    program["diffuse_transmission_factor"].value = dt_val
                if "diffuse_transmission_color_factor" in program:
                    program["diffuse_transmission_color_factor"].value = dt_col
                if "uv_mat" in program:
                    program["uv_mat"].value = uv_mats
                if "uv_off" in program:
                    program["uv_off"].value = uv_offs
                if "uv_set" in program:
                    program["uv_set"].value = uv_sets

            def draw_view(target, matrix, eye, mirrored, hdr_linear=False):
                if not np.isfinite(matrix).all():
                    raise ValueError("camera matrix must be finite")
                try:
                    inv_camera = np.linalg.inv(matrix)
                except np.linalg.LinAlgError as exc:
                    raise ValueError("camera matrix is singular and cannot be inverted") from exc
                if not np.isfinite(inv_camera).all():
                    raise ValueError("inverse camera matrix overflowed")
                target.use()
                ctx.depth_mask = True
                ctx.disable(gl.BLEND)
                target.clear(depth=1)
                ctx.disable(gl.DEPTH_TEST)
                _matrix(self.sky, "inverse_camera", inv_camera)
                for name, value in (("eye", eye), ("light_dir", direction), ("zenith", zenith), ("horizon", horizon)):
                    self.sky[name].value = tuple(value)
                for name, value in (
                    ("env_map", 8),
                    ("use_env_sky", use_env_sky),
                    ("env_intensity", env_intensity),
                    ("env_rot_rad", env_rot_rad),
                    ("exposure", float(scene.exposure)),
                    ("pbr_enabled", bool(scene.pbr)),
                    ("hdr_linear_output", bool(hdr_linear)),
                ):
                    if name in self.sky:
                        self.sky[name].value = value
                self.background.render(vertices=3)
                if opaque_calls or prepared_blends:
                    ctx.enable(gl.DEPTH_TEST)
                    _matrix(program, "camera_matrix", matrix)
                    program["eye"].value = tuple(eye)
                    program["mirror_pass"].value = mirrored
                    if "hdr_linear_output" in program:
                        program["hdr_linear_output"].value = bool(hdr_linear)
                    if "has_scene_grab" in program:
                        program["has_scene_grab"].value = 0
                    for vao, raw_vertices, *state in opaque_calls:
                        if vao is None:
                            clipped = _clip_vertices_to_frustum(raw_vertices, matrix)
                            if len(clipped) == 0:
                                continue
                            cbuf = own(ctx.buffer(clipped.tobytes()))
                            cvao = own(ctx.vertex_array(program, [(cbuf, _VERTEX_FORMAT, *_VERTEX_ATTRS)]))
                            _apply_call_uniforms(*state)
                            cvao.render()
                        else:
                            _apply_call_uniforms(*state)
                            vao.render()
                    if prepared_blends:
                        if any_transmissive_blend and not mirrored:
                            if hdr_linear:
                                if self.hdr_grab_target is None:
                                    gtex = ctx.texture((self.width, self.height), 4, dtype="f2")
                                    gfbo = None
                                    try:
                                        gtex.repeat_x = gtex.repeat_y = False
                                        gfbo = ctx.framebuffer([gtex])
                                    except BaseException:
                                        if gfbo is not None:
                                            gfbo.release()
                                        gtex.release()
                                        raise
                                    self.hdr_grab_texture = self._keep(gtex)
                                    self.hdr_grab_target = self._keep(gfbo)
                                active_grab_tex, active_grab_fbo = self.hdr_grab_texture, self.hdr_grab_target
                            else:
                                if self.grab_target is None:
                                    gtex = ctx.texture((self.width, self.height), 4)
                                    gfbo = None
                                    try:
                                        gtex.repeat_x = gtex.repeat_y = False
                                        gfbo = ctx.framebuffer([gtex])
                                    except BaseException:
                                        if gfbo is not None:
                                            gfbo.release()
                                        gtex.release()
                                        raise
                                    self.grab_texture = self._keep(gtex)
                                    self.grab_target = self._keep(gfbo)
                                active_grab_tex, active_grab_fbo = self.grab_texture, self.grab_target
                            ctx.copy_framebuffer(active_grab_fbo, target)
                            target.use()
                            if self.width > 1 or self.height > 1:
                                active_grab_tex.build_mipmaps()
                                active_grab_tex.filter = (gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR)
                                grab_mip = float(int(math.floor(math.log2(max(self.width, self.height)))))
                            else:
                                active_grab_tex.filter = (gl.LINEAR, gl.LINEAR)
                                grab_mip = 0.0
                            active_grab_tex.use(13)
                            if "has_scene_grab" in program:
                                program["has_scene_grab"].value = 1
                            if "grab_max_mip" in program:
                                program["grab_max_mip"].value = grab_mip
                        eye_arr = np.asarray(eye, dtype='f8')
                        ordered_blends = sorted(
                            prepared_blends,
                            key=lambda entry: -float(np.sum((entry[1] - eye_arr) ** 2)),
                        )
                        ctx.blend_func = (gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA)
                        try:
                            for vertices, _, state in ordered_blends:
                                call_mode_id = state[8]
                                if call_mode_id == 2:
                                    ctx.enable(gl.BLEND)
                                    ctx.depth_mask = False
                                else:
                                    ctx.disable(gl.BLEND)
                                    ctx.depth_mask = True
                                n_tris = len(vertices) // 3
                                if 1 < n_tris <= _MAX_SORTED_BLEND_TRIS:
                                    tris = vertices.reshape(n_tris, 3, -1)
                                    tri_cent = tris[:, :, :3].mean(axis=1).astype('f8')
                                    d2 = np.sum((tri_cent - eye_arr) ** 2, axis=1)
                                    draw_verts = tris[np.argsort(-d2, kind="stable")].reshape(len(vertices), -1)
                                else:
                                    draw_verts = vertices
                                if self._needs_frustum_preclip:
                                    draw_verts = _clip_vertices_to_frustum(draw_verts, matrix)
                                    if len(draw_verts) == 0:
                                        continue
                                bbuf = own(ctx.buffer(np.ascontiguousarray(draw_verts).tobytes()))
                                bvao = own(ctx.vertex_array(program, [(bbuf, _VERTEX_FORMAT, *_VERTEX_ATTRS)]))
                                _apply_call_uniforms(*state)
                                bvao.render()
                        finally:
                            ctx.depth_mask = True
                            ctx.disable(gl.BLEND)
                            if "has_scene_grab" in program:
                                program["has_scene_grab"].value = 0

            self.fallback_texture.use(1)
            if reflection:
                if self.mirror_target is None:
                    size = (max(1, self.width // 2), max(1, self.height // 2))
                    tex = ctx.texture(size, 3)
                    depth_buf = None
                    fbo = None
                    try:
                        tex.repeat_x = tex.repeat_y = False
                        depth_buf = ctx.depth_renderbuffer(size)
                        fbo = ctx.framebuffer([tex], depth_buf)
                    except BaseException:
                        if fbo is not None:
                            fbo.release()
                        if depth_buf is not None:
                            depth_buf.release()
                        tex.release()
                        raise
                    self.mirror_texture = self._keep(tex)
                    self.mirror_depth = self._keep(depth_buf)
                    self.mirror_target = self._keep(fbo)
                mirror = np.diag([1., 1., -1., 1.])
                mirror[2, 3] = 2 * plane
                reflected_eye = np.array(camera.eye, dtype=float)
                reflected_eye[2] = 2 * plane - reflected_eye[2]
                draw_view(self.mirror_target, vp @ mirror, reflected_eye, True, False)
                self.mirror_texture.use(1)
            if not use_hdr_bloom:
                draw_view(self.target, vp, camera.eye, False, False)
                if self.target is not self.resolved:
                    ctx.copy_framebuffer(self.resolved, self.target)
            else:
                self._ensure_hdr_bloom_targets()
                draw_view(self.hdr_target, vp, camera.eye, False, True)
                if self.hdr_target is not self.hdr_resolved:
                    ctx.copy_framebuffer(self.hdr_resolved, self.hdr_target)
                ctx.disable(gl.DEPTH_TEST)
                ctx.disable(gl.BLEND)
                src_tex = self.hdr_resolved_tex
                src_w, src_h = self.width, self.height
                for idx, (mw, mh, mtex, mfbo) in enumerate(self.bloom_mips):
                    mfbo.use()
                    ctx.viewport = (0, 0, mw, mh)
                    src_tex.use(0)
                    self.bloom_down["src_map"].value = 0
                    self.bloom_down["src_texel"].value = (1.0 / max(src_w, 1), 1.0 / max(src_h, 1))
                    self.bloom_down["first_pass"].value = 1 if idx == 0 else 0
                    self.bloom_down["bloom_threshold"].value = float(scene.bloom_threshold)
                    self.bloom_down["bloom_knee"].value = float(scene.bloom_knee)
                    self.bloom_down_vao.render(vertices=3)
                    src_tex, src_w, src_h = mtex, mw, mh
                ctx.enable(gl.BLEND)
                ctx.blend_func = (gl.ONE, gl.ONE)
                radius = float(scene.bloom_radius)
                try:
                    for idx in range(len(self.bloom_mips) - 1, 0, -1):
                        sw, sh, stex, _ = self.bloom_mips[idx]
                        dw, dh, _, dfbo = self.bloom_mips[idx - 1]
                        dfbo.use()
                        ctx.viewport = (0, 0, dw, dh)
                        stex.use(0)
                        self.bloom_up["src_map"].value = 0
                        self.bloom_up["tent_step"].value = (radius / max(sw, 1), radius / max(sh, 1))
                        self.bloom_up_vao.render(vertices=3)
                finally:
                    ctx.disable(gl.BLEND)
                    ctx.blend_func = (gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA)
                self.resolved.use()
                ctx.viewport = (0, 0, self.width, self.height)
                self.hdr_resolved_tex.use(0)
                self.bloom_mips[0][2].use(1)
                self.bloom_composite["hdr_scene_map"].value = 0
                self.bloom_composite["bloom_map"].value = 1
                self.bloom_composite["bloom_strength"].value = float(scene.bloom_strength)
                self.bloom_composite["pbr_enabled"].value = bool(scene.pbr)
                self.bloom_composite_vao.render(vertices=3)
                self.fallback_texture.use(1)
