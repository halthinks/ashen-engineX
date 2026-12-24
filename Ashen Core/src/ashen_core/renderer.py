# Modified in 2026 by halthinks (ashen-engineX 0.2.0) from Ashen Core 0.1.0rc6:
# added headless Linux EGL/X11/OSMesa context selection, device_index, PBR/clearcoat/emissive/texture bindings, and matrix/lifecycle hardening.
"""Offscreen OpenGL pipeline. All targets belong to one Renderer."""
from contextlib import ExitStack
from importlib.resources import files
from itertools import product
import os
import sys

import moderngl as gl
import numpy as np

from .scene import Camera, Scene, TextureMap, unit, vector, view_matrix

_VALID_BACKENDS = frozenset({"auto", "default", "egl", "x11", "osmesa", "wgl", "cgl", "headless"})
_VERTEX_FORMAT = "3f 3f 2f 3f 3f 1f 1f 3f"
_VERTEX_ATTRS = ("point", "normal", "uv", "pigment", "finish", "mirror", "coat", "glow")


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
        kwargs = {"require": require}
        # glcontext selects X11/GLX on Linux when backend is omitted and rejects backend="x11".
        if name and name not in ("default", "x11"):
            kwargs["backend"] = name
        if name == "egl" and idx is not None:
            kwargs["device_index"] = idx
        return gl.create_standalone_context(**kwargs), (name or "default")

    if requested and requested != "auto":
        return _try(requested)

    if not sys.platform.startswith("linux"):
        return _try("default")

    # On Linux, prefer headless EGL first (works on Colab NVIDIA GPUs and headless
    # cloud/workstation servers without an X11 display), then X11/GLX if DISPLAY is
    # present, and finally OSMesa software fallback.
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


def _geometry_batches(scene):
    batches = []
    casters = []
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
        mat = item.material
        attrs = np.r_[
            mat.linear_rgb(),
            mat.roughness,
            mat.metallic,
            mat.grain,
            mat.reflection,
            mat.clearcoat,
            mat.emissive_linear_rgb(),
        ]
        chunk = np.column_stack((pos, normals, uvs, np.broadcast_to(attrs, (len(pos), 11)))).astype('f4')
        tex_key = (
            mat.base_texture,
            mat.metallic_roughness_texture,
            mat.normal_texture,
            mat.emissive_texture,
            float(mat.normal_scale) if mat.normal_texture is not None else 1.0,
        )
        if current_chunks and tex_key != current_key:
            batches.append((np.concatenate(current_chunks), current_key))
            current_chunks = [chunk]
            current_key = tex_key
        else:
            current_chunks.append(chunk)
            current_key = tex_key
        if item.casts_shadow:
            casters.append(pos.astype('f4'))

    if current_chunks:
        batches.append((np.concatenate(current_chunks), current_key))
    return batches, (np.concatenate(casters) if casters else None)


def _geometry(scene):
    batches, casters = _geometry_batches(scene)
    vertices = np.concatenate([b[0] for b in batches]) if batches else None
    return vertices, casters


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
        self._resources = ExitStack()
        self.backend = None
        self._closed = False
        self.mirror_texture = None
        self.mirror_depth = None
        self.mirror_target = None
        try:
            ctx, used_backend = _create_context(require=330, backend=backend, device_index=device_index)
            self.ctx = self._keep(ctx)
            self.backend = used_backend
            if max(width, height, shadow_size) > ctx.info["GL_MAX_TEXTURE_SIZE"] or samples > ctx.max_samples and samples != 1:
                raise ValueError("target exceeds device limits; reduce dimensions, samples or shadow size")
            shaders = files("ashen_core").joinpath("shaders")

            def program(stem):
                return self._keep(ctx.program(vertex_shader=shaders.joinpath(stem + '.vert').read_text(),
                                              fragment_shader=shaders.joinpath(stem + '.frag').read_text()))

            self.surface, self.depth, self.sky = program('surface'), program('depth'), program('sky')
            self.background = self._keep(ctx.vertex_array(self.sky, []))
            self.shadow = self._keep(ctx.depth_texture((shadow_size, shadow_size)))
            self.shadow.compare_func = ''
            self.shadow.filter = gl.NEAREST, gl.NEAREST
            self.shadow.repeat_x = self.shadow.repeat_y = False
            # Per-texel geometric slope of the triangle that won the depth test.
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

    def close(self):
        self._closed = True
        self._resources.close()
        self.mirror_target = self.mirror_texture = self.mirror_depth = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def device(self):
        return {key: self.ctx.info[key] for key in ("GL_VENDOR", "GL_RENDERER", "GL_VERSION", "GL_MAX_TEXTURE_SIZE", "GL_MAX_SAMPLES")}

    def render(self, scene: Scene, camera: Camera, *, shadows=True):
        """Return top-down RGB8. Rebuild scene buffers from current instances."""
        if self._closed:
            raise RuntimeError("Renderer is closed")
        if not np.isfinite([scene.ambient, scene.fog, scene.exposure, scene.fill_power]).all() or min(scene.ambient, scene.fog, scene.fill_power) < 0 or scene.exposure <= 0:
            raise ValueError("ambient, fog, fill_power must be finite and nonnegative, and exposure must be positive")
        horizon, zenith = vector(scene.horizon, "horizon"), vector(scene.zenith, "zenith")
        fill_color = vector(scene.fill_color, "fill_color")
        if (horizon < 0).any() or (zenith < 0).any() or (fill_color < 0).any():
            raise ValueError("horizon, zenith and fill_color components must be nonnegative")
        vp = camera.matrix(self.width / self.height)
        direction = unit(scene.sun.direction, "sun direction")
        batches, casters = _geometry_batches(scene)
        light = _sun_matrix(casters, direction)
        ctx = self.ctx
        max_tex = int(ctx.info["GL_MAX_TEXTURE_SIZE"])
        with ExitStack() as temporary:
            def own(obj):
                temporary.callback(obj.release)
                return obj

            uploaded_textures: dict[TextureMap, gl.Texture] = {}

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

            self.shadow_target.use()
            self.shadow_target.clear(depth=1)
            ctx.enable_only(gl.DEPTH_TEST)
            if shadows and casters is not None:
                buf = own(ctx.buffer(casters.tobytes()))
                depth_vao = own(ctx.vertex_array(self.depth, [(buf, "3f", "point")]))
                _matrix(self.depth, "sun_matrix", light)
                depth_vao.render()
            program = self.surface
            draw_calls = []
            for vertices, tex_key in batches:
                buf = own(ctx.buffer(vertices.tobytes()))
                vao = own(ctx.vertex_array(program, [(buf, _VERTEX_FORMAT, *_VERTEX_ATTRS)]))
                base_tm, mr_tm, norm_tm, em_tm, norm_scale = tex_key
                gl_texs = (
                    get_gl_texture(base_tm),
                    get_gl_texture(mr_tm),
                    get_gl_texture(norm_tm),
                    get_gl_texture(em_tm),
                )
                flags = (
                    int(base_tm is not None),
                    int(mr_tm is not None),
                    int(norm_tm is not None),
                    int(em_tm is not None),
                )
                draw_calls.append((vao, gl_texs, flags, norm_scale))

            reflection = scene.reflection_z is not None
            plane = float(scene.reflection_z) if reflection else 0.0
            if not np.isfinite([plane, scene.surface_time]).all():
                raise ValueError("reflection_z and surface_time must be finite")
            _matrix(program, "sun_matrix", light)
            for name, value in (("light_dir", direction), ("light_color", scene.sun.color), ("horizon", horizon), ("fill_color", fill_color)):
                program[name].value = tuple(value)
            for name, value in (("power", scene.sun.power), ("ambient", scene.ambient), ("fog_density", scene.fog),
                                ("shadows_on", bool(shadows and casters is not None)), ("shadow_map", 0),
                                ("mirror_map", 1), ("mirror_enabled", reflection), ("surface_time", scene.surface_time),
                                ("plane_z", plane), ("viewport_px", (self.width, self.height)),
                                ("pbr_enabled", bool(scene.pbr)), ("exposure", float(scene.exposure)),
                                ("fill_power", float(scene.fill_power)),
                                ("base_color_map", 3), ("metallic_roughness_map", 4),
                                ("normal_map", 5), ("emissive_map", 6)):
                if name in program:
                    program[name].value = value
            self.shadow.use(0)
            self.caster_slope.use(2)
            program["caster_slope_map"].value = 2
            self.white_texture.use(3)
            self.white_texture.use(4)
            self.white_texture.use(5)
            self.white_texture.use(6)

            def draw_view(target, matrix, eye, mirrored):
                if not np.isfinite(matrix).all():
                    raise ValueError("camera matrix must be finite")
                try:
                    inv_camera = np.linalg.inv(matrix)
                except np.linalg.LinAlgError as exc:
                    raise ValueError("camera matrix is singular and cannot be inverted") from exc
                if not np.isfinite(inv_camera).all():
                    raise ValueError("inverse camera matrix overflowed")
                target.use()
                target.clear(depth=1)
                ctx.disable(gl.DEPTH_TEST)
                _matrix(self.sky, "inverse_camera", inv_camera)
                for name, value in (("eye", eye), ("light_dir", direction), ("zenith", zenith), ("horizon", horizon)):
                    self.sky[name].value = tuple(value)
                self.background.render(vertices=3)
                if draw_calls:
                    ctx.enable(gl.DEPTH_TEST)
                    _matrix(program, "camera_matrix", matrix)
                    program["eye"].value = tuple(eye)
                    program["mirror_pass"].value = mirrored
                    for vao, gl_texs, flags, norm_scale in draw_calls:
                        gl_texs[0].use(3)
                        gl_texs[1].use(4)
                        gl_texs[2].use(5)
                        gl_texs[3].use(6)
                        if "tex_flags" in program:
                            program["tex_flags"].value = flags
                        if "normal_scale" in program:
                            program["normal_scale"].value = norm_scale
                        vao.render()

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
                draw_view(self.mirror_target, vp @ mirror, reflected_eye, True)
                self.mirror_texture.use(1)
            draw_view(self.target, vp, camera.eye, False)
            if self.target is not self.resolved:
                ctx.copy_framebuffer(self.resolved, self.target)
            rgb = self.resolved.read(components=3, alignment=1)
            return np.frombuffer(rgb, dtype='u1').reshape(self.height, self.width, 3)[::-1].copy()
