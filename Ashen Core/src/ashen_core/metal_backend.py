# Created in 2026 by halthinks (ashen-engineX 0.3.0):
# Native macOS Apple Silicon Metal.framework offscreen GPU backend implementing
# a ModernGL-compatible context over pre-transpiled MSL 2.4 shaders and _metal_bridge.m.
"""Zero-external-pip-dependency native macOS Metal.framework GPU backend."""
from __future__ import annotations

import ctypes
from hashlib import sha256
from importlib.resources import files
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile

import moderngl as gl
import numpy as np

_DTYPE_INFO = {
    "f1": (1, np.uint8, 255),
    "u1": (1, np.uint8, 255),
    "f2": (2, np.float16, np.float16(1.0)),
    "f4": (4, np.float32, np.float32(1.0)),
}

_TYPE_LAYOUT = {
    "float": ("f", 1, 4),
    "vec2": ("f", 2, 8),
    "vec3": ("f", 3, 12),
    "vec4": ("f", 4, 16),
    "int": ("i", 1, 4),
    "ivec2": ("i", 2, 8),
    "ivec3": ("i", 3, 12),
    "ivec4": ("i", 4, 16),
    "uint": ("I", 1, 4),
    "mat3": ("f", 12, 48),
    "mat4": ("f", 16, 64),
}

class _ValidObject:
    __slots__ = ()


class InvalidObject:
    __slots__ = ()


_VALID_MGLO = _ValidObject()
_INVALID_MGLO = InvalidObject()

_BRIDGE_LIB = None
_MANIFEST_CACHE = None
_RUNTIME_SHADER_CACHE: dict[str, dict] = {}


def _load_bridge():
    global _BRIDGE_LIB
    if _BRIDGE_LIB is not None:
        return _BRIDGE_LIB
    if sys.platform != "darwin":
        raise RuntimeError("Metal GPU backend is only supported on macOS (darwin)")
    src_bytes = files("ashen_core").joinpath("_metal_bridge.m").read_bytes()
    digest = sha256(src_bytes).hexdigest()[:20]
    cache_dir = Path(tempfile.gettempdir()) / f"ashen_metal_cache_{os.getuid()}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    dylib_path = cache_dir / f"libashen_metal_{digest}.dylib"
    if not dylib_path.is_file():
        clang = shutil.which("clang") or "/usr/bin/clang"
        if not os.path.exists(clang):
            raise RuntimeError("macOS /usr/bin/clang is required to compile the native Metal bridge")
        tmp_src = cache_dir / f"_metal_bridge_{os.getpid()}_{digest}.m"
        tmp_out = cache_dir / f"libashen_metal_{os.getpid()}_{digest}.dylib.tmp"
        try:
            tmp_src.write_bytes(src_bytes)
            proc = subprocess.run(
                [
                    clang,
                    "-dynamiclib",
                    "-O3",
                    "-fobjc-arc",
                    "-framework",
                    "Foundation",
                    "-framework",
                    "Metal",
                    "-framework",
                    "IOSurface",
                    "-framework",
                    "CoreVideo",
                    "-framework",
                    "CoreMedia",
                    "-framework",
                    "VideoToolbox",
                    "-framework",
                    "AVFoundation",
                    str(tmp_src),
                    "-o",
                    str(tmp_out),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Failed to compile _metal_bridge.m:\n{proc.stdout}")
            os.replace(tmp_out, dylib_path)
        finally:
            tmp_src.unlink(missing_ok=True)
            tmp_out.unlink(missing_ok=True)

    lib = ctypes.CDLL(str(dylib_path))
    vp = ctypes.c_void_p
    cp = ctypes.c_char_p
    ip = ctypes.POINTER(ctypes.c_int)
    vp_p = ctypes.POINTER(ctypes.c_void_p)
    sz = ctypes.c_size_t
    ci = ctypes.c_int
    cd = ctypes.c_double

    lib.ashen_mtl_ctx_create.argtypes = [cp, sz]
    lib.ashen_mtl_ctx_create.restype = vp
    lib.ashen_mtl_ctx_info.argtypes = [vp, cp, sz, ip, ip]
    lib.ashen_mtl_ctx_info.restype = None
    lib.ashen_mtl_ctx_release.argtypes = [vp]
    lib.ashen_mtl_ctx_release.restype = None

    lib.ashen_mtl_prog_create.argtypes = [vp, cp, cp, ci, cp, cp, ci, cp, sz]
    lib.ashen_mtl_prog_create.restype = vp
    lib.ashen_mtl_prog_release.argtypes = [vp]
    lib.ashen_mtl_prog_release.restype = None

    lib.ashen_mtl_buf_create.argtypes = [vp, vp, sz]
    lib.ashen_mtl_buf_create.restype = vp
    lib.ashen_mtl_buf_write.argtypes = [vp, vp, sz, vp, sz]
    lib.ashen_mtl_buf_write.restype = None
    lib.ashen_mtl_buf_release.argtypes = [vp]
    lib.ashen_mtl_buf_release.restype = None

    lib.ashen_mtl_tex_create.argtypes = [vp, ci, ci, ci, ci, ci, ci, vp, sz, cp, sz]
    lib.ashen_mtl_tex_create.restype = vp
    lib.ashen_mtl_tex_set_sampler.argtypes = [vp, ci, ci, ci, ci, ci]
    lib.ashen_mtl_tex_set_sampler.restype = None
    lib.ashen_mtl_tex_build_mipmaps.argtypes = [vp, vp]
    lib.ashen_mtl_tex_build_mipmaps.restype = None
    lib.ashen_mtl_tex_release.argtypes = [vp]
    lib.ashen_mtl_tex_release.restype = None

    lib.ashen_mtl_fbo_create.argtypes = [vp, vp, ci, ci, ci]
    lib.ashen_mtl_fbo_create.restype = vp
    lib.ashen_mtl_fbo_clear.argtypes = [vp, vp, ci, cd, cd, cd, cd, ci, cd, cp, sz]
    lib.ashen_mtl_fbo_clear.restype = ci
    lib.ashen_mtl_fbo_clear_rect.argtypes = [vp, vp, ci, ci, ci, ci, cd, cd, cd, cd, cp, sz]
    lib.ashen_mtl_fbo_clear_rect.restype = ci
    lib.ashen_mtl_fbo_copy.argtypes = [vp, vp, vp, cp, sz]
    lib.ashen_mtl_fbo_copy.restype = ci
    lib.ashen_mtl_fbo_read.argtypes = [vp, vp, ci, ci, vp, sz, cp, sz]
    lib.ashen_mtl_fbo_read.restype = ci
    lib.ashen_mtl_fbo_release.argtypes = [vp]
    lib.ashen_mtl_fbo_release.restype = None

    lib.ashen_mtl_draw.argtypes = [
        vp, vp, vp,
        ci, ci, ci, ci,
        ci, ci,
        ci, ci, ci, ci, ci,
        vp, sz,
        ci, ip, ip, vp_p,
        ci, vp_p, ip, ip,
        ci, ip, ip, ip, ip,
        ci, ci, ci, ci,
        cp, sz,
    ]
    lib.ashen_mtl_draw.restype = ci

    lib.ashen_mtl_vid_open.argtypes = [vp, cp, cp, ci, ci, cd, ci, cp, sz]
    lib.ashen_mtl_vid_open.restype = vp
    lib.ashen_mtl_vid_append_fbo.argtypes = [vp, vp, ctypes.c_int64, cp, sz]
    lib.ashen_mtl_vid_append_fbo.restype = ci
    lib.ashen_mtl_vid_close.argtypes = [vp, ci, cp, sz]
    lib.ashen_mtl_vid_close.restype = ci
    _BRIDGE_LIB = lib
    return lib


def _load_manifest() -> dict:
    global _MANIFEST_CACHE
    if _MANIFEST_CACHE is None:
        raw = files("ashen_core").joinpath("shaders", "metal", "metal_manifest.json").read_text(encoding="utf-8")
        _MANIFEST_CACHE = json.loads(raw)
    return _MANIFEST_CACHE


def _transpile_custom_glsl_pair(vertex_shader: str, fragment_shader: str, pair_hash: str) -> dict:
    """Optional runtime fallback for non-core custom GLSL 330 shaders (e.g. standalone examples)."""
    cached = _RUNTIME_SHADER_CACHE.get(pair_hash)
    if cached is not None:
        return cached
    glslang = shutil.which("glslangValidator")
    spvc = shutil.which("spirv-cross")
    if not glslang or not spvc:
        raise RuntimeError(
            "Custom GLSL shader is not in precompiled ashen_core/shaders/metal/ manifest, "
            "and glslangValidator / spirv-cross were not found on PATH."
        )

    def _parse_decls(src: str):
        clean_lines = []
        consts = []
        ins = []
        outs = []
        samplers = []
        uniforms = []
        for raw_line in src.splitlines():
            s = raw_line.strip()
            if s.startswith("#version"):
                continue
            m_c = re.match(r"^const\s+(int|uint|float)\s+(\w+)\s*=\s*([^;]+);$", s)
            if m_c:
                consts.append(s)
                continue
            m_io = re.match(r"^(?:(centroid|flat|smooth)\s+)?(in|out)\s+(\w+)\s+(\w+)\s*;$", s)
            if m_io:
                qual, direction, typ, name = m_io.groups()
                (ins if direction == "in" else outs).append((qual or "", typ, name))
                continue
            m_u = re.match(r"^uniform\s+(\w+)\s+(\w+)(?:\s*\[([^\]]+)\])?\s*;$", s)
            if m_u:
                utyp, uname, uarr = m_u.groups()
                if utyp.startswith("sampler"):
                    samplers.append((utyp, uname))
                else:
                    uniforms.append((utyp, uname, uarr))
                continue
            clean_lines.append(raw_line)
        return consts, ins, outs, samplers, uniforms, "\n".join(clean_lines)

    vc, vins, vouts, vsamp, vuni, vbody = _parse_decls(vertex_shader)
    fc, fins, fouts, fsamp, funi, fbody = _parse_decls(fragment_shader)

    all_consts = list(dict.fromkeys(vc + fc))
    all_samplers = list(dict.fromkeys(vsamp + fsamp))
    seen_u = {}
    merged_u = []
    bool_names = set()
    for utyp, uname, uarr in vuni + funi:
        if uname not in seen_u:
            seen_u[uname] = (utyp, uarr)
            merged_u.append((utyp, uname, uarr))
            if utyp == "bool":
                bool_names.add(uname)

    # Match varying locations between vertex outputs and fragment inputs by name
    vout_locs = {name: idx for idx, (_, _, name) in enumerate(vouts)}
    next_loc = len(vouts)
    fin_locs = {}
    for _, _, name in fins:
        if name in vout_locs:
            fin_locs[name] = vout_locs[name]
        else:
            fin_locs[name] = next_loc
            next_loc += 1

    def _build_450(is_vert: bool) -> str:
        out = ["#version 450", "#define gl_VertexID gl_VertexIndex", "#define gl_InstanceID gl_InstanceIndex"]
        out.extend(all_consts)
        if is_vert:
            for idx, (q, t, n) in enumerate(vins):
                qp = f"{q} " if q else ""
                out.append(f"layout(location = {idx}) {qp}in {t} {n};")
            for idx, (q, t, n) in enumerate(vouts):
                qp = f"{q} " if q else ""
                out.append(f"layout(location = {idx}) {qp}out {t} {n};")
        else:
            for q, t, n in fins:
                qp = f"{q} " if q else ""
                out.append(f"layout(location = {fin_locs[n]}) {qp}in {t} {n};")
            for idx, (q, t, n) in enumerate(fouts):
                qp = f"{q} " if q else ""
                out.append(f"layout(location = {idx}) {qp}out {t} {n};")
        for sidx, (st, sn) in enumerate(all_samplers, start=1):
            out.append(f"layout(set = 0, binding = {sidx}) uniform {st} {sn};")
        if merged_u:
            out.append("layout(std140, set = 0, binding = 0) uniform AshenUBO {")
            for ut, un, ua in merged_u:
                arr_s = f"[{ua}]" if ua else ""
                if ut == "bool":
                    out.append(f"    int _ubo_{un}{arr_s};")
                else:
                    out.append(f"    {ut} {un}{arr_s};")
            out.append("};")
            for bn in sorted(bool_names):
                out.append(f"#define {bn} (_ubo_{bn} != 0)")
        out.append(vbody if is_vert else fbody)
        return "\n".join(out) + "\n"

    with tempfile.TemporaryDirectory(prefix="ashen_spvc_") as td:
        tdp = Path(td)
        vf = tdp / "custom.vert"
        ff = tdp / "custom.frag"
        vspv = tdp / "custom.vert.spv"
        fspv = tdp / "custom.frag.spv"
        vf.write_text(_build_450(True), encoding="utf-8")
        ff.write_text(_build_450(False), encoding="utf-8")
        for src_p, spv_p in ((vf, vspv), (ff, fspv)):
            r = subprocess.run([glslang, "-G", "-o", str(spv_p), str(src_p)], capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"glslangValidator failed:\n{r.stdout}\n{r.stderr}")

        vmsl = subprocess.run(
            [spvc, str(vspv), "--msl", "--msl-version", "20400", "--fixup-clipspace", "--flip-vert-y", "--rename-entry-point", "main", "custom_vs", "vert"],
            capture_output=True, text=True, check=True,
        ).stdout
        fmsl = subprocess.run(
            [spvc, str(fspv), "--msl", "--msl-version", "20400", "--rename-entry-point", "main", "custom_fs", "frag"],
            capture_output=True, text=True, check=True,
        ).stdout
        vref = json.loads(subprocess.run([spvc, str(vspv), "--reflect"], capture_output=True, text=True, check=True).stdout)
        fref = json.loads(subprocess.run([spvc, str(fspv), "--reflect"], capture_output=True, text=True, check=True).stdout)

    ubo_size = 0
    uniforms = {}
    for ref in (vref, fref):
        for ubo in ref.get("ubos", []):
            if ubo.get("name") == "AshenUBO":
                ubo_size = max(ubo_size, int(ubo["block_size"]))
                tdef = ref["types"][ubo["type"]]
                for mem in tdef.get("members", []):
                    rn = mem["name"]
                    is_b = rn.startswith("_ubo_") and rn[5:] in bool_names
                    un = rn[5:] if is_b else rn
                    mt = mem["type"]
                    fmt_ch, cnt, eb = _TYPE_LAYOUT[mt]
                    arr_l = int(mem["array"][0]) if "array" in mem else 0
                    stride = int(mem.get("array_stride", eb))
                    uniforms[un] = {
                        "offset": int(mem["offset"]),
                        "type": mt,
                        "fmt": fmt_ch,
                        "count": cnt,
                        "bytes": eb,
                        "array": arr_l,
                        "stride": stride,
                        "is_bool": is_b,
                    }

    vs_tex = {n: int(s) for n, s in re.findall(r"texture2d<float>\s+(\w+)\s+\[\[texture\((\d+)\)\]\]", vmsl)}
    fs_tex = {n: int(s) for n, s in re.findall(r"texture2d<float>\s+(\w+)\s+\[\[texture\((\d+)\)\]\]", fmsl)}
    samplers_map = {
        sn: {"vs_slot": vs_tex.get(sn, -1), "fs_slot": fs_tex.get(sn, -1)}
        for sn in sorted(set(vs_tex) | set(fs_tex))
    }
    attrs_map = {
        inp["name"]: {"location": int(inp["location"]), "type": inp["type"]}
        for inp in vref.get("inputs", [])
    }
    spec = {
        "vs_src": vmsl,
        "vs_entry": "custom_vs",
        "vs_has_ubo": "constant AshenUBO&" in vmsl,
        "fs_src": fmsl,
        "fs_entry": "custom_fs",
        "fs_has_ubo": "constant AshenUBO&" in fmsl,
        "ubo_size": ((ubo_size + 15) & ~15) if ubo_size > 0 else 0,
        "uniforms": uniforms,
        "samplers": samplers_map,
        "attributes": attrs_map,
    }
    _RUNTIME_SHADER_CACHE[pair_hash] = spec
    return spec


class _MetalUniform:
    __slots__ = ("_buf", "_offset", "_fmt", "_count", "_bytes", "_array", "_stride", "_is_bool", "_pack_single")

    def __init__(self, buf: bytearray, meta: dict):
        self._buf = buf
        self._offset = int(meta["offset"])
        self._fmt = meta["fmt"]
        self._count = int(meta["count"])
        self._bytes = int(meta["bytes"])
        self._array = int(meta["array"])
        self._stride = int(meta["stride"])
        self._is_bool = bool(meta["is_bool"])
        self._pack_single = struct.Struct(f"<{self._count}{self._fmt}")

    @property
    def value(self):
        vals = self._pack_single.unpack_from(self._buf, self._offset)
        if self._is_bool:
            return bool(vals[0])
        return vals[0] if self._count == 1 else vals

    @value.setter
    def value(self, val):
        if self._is_bool:
            self._pack_single.pack_into(self._buf, self._offset, 1 if bool(val) else 0)
            return
        conv = float if self._fmt == "f" else int
        if self._array == 0:
            if self._count == 1:
                self._pack_single.pack_into(self._buf, self._offset, conv(val))
            else:
                self._pack_single.pack_into(self._buf, self._offset, *(conv(x) for x in val))
        else:
            ps = self._pack_single
            base = self._offset
            st = self._stride
            if self._count == 1:
                for idx, item in enumerate(val):
                    if idx >= self._array:
                        break
                    ps.pack_into(self._buf, base + idx * st, conv(item))
            else:
                for idx, item in enumerate(val):
                    if idx >= self._array:
                        break
                    ps.pack_into(self._buf, base + idx * st, *(conv(x) for x in item))

    def write(self, data: bytes | bytearray | memoryview):
        raw = memoryview(data)
        n = len(raw)
        self._buf[self._offset : self._offset + n] = raw


class _MetalSamplerUniform:
    __slots__ = ("_units", "_name")

    def __init__(self, units: dict[str, int], name: str):
        self._units = units
        self._name = name

    @property
    def value(self) -> int:
        return self._units.get(self._name, 0)

    @value.setter
    def value(self, unit: int):
        self._units[self._name] = int(unit)


class _MetalProgram:
    def __init__(self, ctx: MetalContext, ptr: int, spec: dict):
        self.mglo = _VALID_MGLO
        self._ctx = ctx
        self._ptr = ptr
        self._ubo_size = int(spec["ubo_size"])
        self._ubo_buf = bytearray(self._ubo_size) if self._ubo_size > 0 else bytearray()
        self._ubo_ctype = (ctypes.c_char * self._ubo_size).from_buffer(self._ubo_buf) if self._ubo_size > 0 else None
        self._sampler_units: dict[str, int] = {name: 0 for name in spec["samplers"]}
        self._sampler_order = [
            (name, int(sinfo["vs_slot"]), int(sinfo["fs_slot"]))
            for name, sinfo in spec["samplers"].items()
        ]
        n_samp = len(self._sampler_order)
        self._vs_slots_arr = (ctypes.c_int * max(1, n_samp))(*([s[1] for s in self._sampler_order] or [0]))
        self._fs_slots_arr = (ctypes.c_int * max(1, n_samp))(*([s[2] for s in self._sampler_order] or [0]))
        self._members: dict[str, _MetalUniform | _MetalSamplerUniform] = {}
        for uname, umeta in spec["uniforms"].items():
            self._members[uname] = _MetalUniform(self._ubo_buf, umeta)
        for sname in spec["samplers"]:
            self._members[sname] = _MetalSamplerUniform(self._sampler_units, sname)
        self._attributes: dict[str, int] = {
            aname: int(ainfo["location"]) for aname, ainfo in spec["attributes"].items()
        }

    def __contains__(self, name: str) -> bool:
        return name in self._members

    def __getitem__(self, name: str):
        return self._members[name]

    def get(self, name: str, default=None):
        return self._members.get(name, default)

    def release(self):
        self.mglo = _INVALID_MGLO
        if self._ptr:
            self._ctx._lib.ashen_mtl_prog_release(self._ptr)
            self._ptr = None


class _MetalBuffer:
    def __init__(self, ctx: MetalContext, ptr: int, size: int):
        self.mglo = _VALID_MGLO
        self._ctx = ctx
        self._ptr = ptr
        self.size = size

    def write(self, data: bytes | bytearray | memoryview, *, offset: int = 0):
        raw = bytes(data)
        self._ctx._lib.ashen_mtl_buf_write(self._ctx._ptr, self._ptr, offset, raw, len(raw))

    def release(self):
        self.mglo = _INVALID_MGLO
        if self._ptr:
            self._ctx._lib.ashen_mtl_buf_release(self._ptr)
            self._ptr = None


class _MetalTexture:
    def __init__(
        self,
        ctx: MetalContext,
        ptr: int,
        size: tuple[int, int],
        components: int,
        dtype: str,
        samples: int,
        is_depth: bool,
    ):
        self.mglo = _VALID_MGLO
        self._ctx = ctx
        self._ptr = ptr
        self.size = (int(size[0]), int(size[1]))
        self.width, self.height = self.size
        self.components = int(components)
        self.dtype = dtype
        self.samples = int(samples)
        self._is_depth = bool(is_depth)
        self._filter = (gl.NEAREST, gl.NEAREST) if is_depth else (gl.LINEAR, gl.LINEAR)
        self._repeat_x = not is_depth
        self._repeat_y = not is_depth
        self.compare_func = ""

    def _sync_sampler(self):
        if not self._ptr:
            return
        min_f, mag_f = self._filter
        if min_f == gl.NEAREST:
            min_c, mip_c = 0, 0
        elif min_f == gl.LINEAR:
            min_c, mip_c = 1, 0
        elif min_f == gl.NEAREST_MIPMAP_NEAREST:
            min_c, mip_c = 0, 1
        elif min_f == gl.LINEAR_MIPMAP_NEAREST:
            min_c, mip_c = 1, 1
        elif min_f == gl.NEAREST_MIPMAP_LINEAR:
            min_c, mip_c = 0, 2
        else:
            min_c, mip_c = 1, 2
        mag_c = 0 if mag_f == gl.NEAREST else 1
        self._ctx._lib.ashen_mtl_tex_set_sampler(
            self._ptr, min_c, mag_c, mip_c, int(bool(self._repeat_x)), int(bool(self._repeat_y))
        )

    @property
    def filter(self):
        return self._filter

    @filter.setter
    def filter(self, val):
        self._filter = (int(val[0]), int(val[1]))
        self._sync_sampler()

    @property
    def repeat_x(self) -> bool:
        return self._repeat_x

    @repeat_x.setter
    def repeat_x(self, val: bool):
        self._repeat_x = bool(val)
        self._sync_sampler()

    @property
    def repeat_y(self) -> bool:
        return self._repeat_y

    @repeat_y.setter
    def repeat_y(self, val: bool):
        self._repeat_y = bool(val)
        self._sync_sampler()

    def build_mipmaps(self, base: int = 0, max_level: int = 1000):
        if self._ptr:
            self._ctx._lib.ashen_mtl_tex_build_mipmaps(self._ctx._ptr, self._ptr)

    def use(self, location: int = 0):
        self._ctx._bound_textures[int(location)] = self

    def release(self):
        if self._ptr:
            for unit, bound in list(self._ctx._bound_textures.items()):
                if bound is self:
                    del self._ctx._bound_textures[unit]
            self._ctx._lib.ashen_mtl_tex_release(self._ptr)
            self._ptr = None
        self.mglo = _INVALID_MGLO


class _MetalFramebuffer:
    def __init__(
        self,
        ctx: MetalContext,
        ptr: int,
        size: tuple[int, int],
        samples: int,
        color0: _MetalTexture | None,
        depth: _MetalTexture | None,
        owned_attachments: tuple[_MetalTexture, ...] = (),
    ):
        self.mglo = _VALID_MGLO
        self.color_mask = (True, True, True, True)
        self.depth_mask = True
        self._ctx = ctx
        self._ptr = ptr
        self.size = (int(size[0]), int(size[1]))
        self.width, self.height = self.size
        self.samples = int(samples)
        self._color0 = color0
        self._depth = depth
        self._owned = owned_attachments
        self.color_attachments = (color0,) if color0 is not None else ()
        self.depth_attachment = depth

    def use(self):
        self._ctx._active_fbo = self
        self._ctx.viewport = (0, 0, self.width, self.height)

    def clear(
        self,
        red: float = 0.0,
        green: float = 0.0,
        blue: float = 0.0,
        alpha: float = 0.0,
        depth: float = 1.0,
        viewport=None,
    ):
        err = ctypes.create_string_buffer(512)
        if viewport is not None:
            vx, vy, vw, vh = (int(viewport[0]), int(viewport[1]), int(viewport[2]), int(viewport[3]))
            if (vx, vy, vw, vh) != (0, 0, self.width, self.height):
                rc = self._ctx._lib.ashen_mtl_fbo_clear_rect(
                    self._ctx._ptr, self._ptr,
                    vx, vy, vw, vh,
                    float(red), float(green), float(blue), float(alpha),
                    err, 512,
                )
                if rc != 0:
                    raise RuntimeError(err.value.decode("utf-8", errors="replace"))
                self._ctx._active_fbo = self
                return
        rc = self._ctx._lib.ashen_mtl_fbo_clear(
            self._ctx._ptr,
            self._ptr,
            1 if self._color0 is not None else 0,
            float(red),
            float(green),
            float(blue),
            float(alpha),
            1 if self._depth is not None else 0,
            float(depth),
            err,
            512,
        )
        if rc != 0:
            raise RuntimeError(err.value.decode("utf-8", errors="replace"))
        self._ctx._active_fbo = self

    def read(
        self,
        viewport=None,
        components: int = 3,
        *,
        attachment: int = 0,
        alignment: int = 1,
        dtype: str = "f1",
    ) -> bytes:
        if self._color0 is None:
            raise RuntimeError("Framebuffer has no color attachment")
        elem_sz, _, _ = _DTYPE_INFO[self._color0.dtype]
        raw_row = self.width * int(components) * elem_sz
        align = max(1, int(alignment))
        aligned_row = ((raw_row + align - 1) // align) * align
        total = aligned_row * self.height
        out = ctypes.create_string_buffer(total)
        err = ctypes.create_string_buffer(512)
        rc = self._ctx._lib.ashen_mtl_fbo_read(
            self._ctx._ptr,
            self._ptr,
            int(components),
            align,
            out,
            total,
            err,
            512,
        )
        if rc != 0:
            raise RuntimeError(err.value.decode("utf-8", errors="replace"))
        return out.raw

    def release(self):
        if self._ptr:
            if self._ctx._active_fbo is self:
                self._ctx._active_fbo = None
            self._ctx._lib.ashen_mtl_fbo_release(self._ptr)
            self._ptr = None
        for att in self._owned:
            att.release()
        self._owned = ()
        self.mglo = _INVALID_MGLO


def _parse_buffer_format(fmt: str) -> tuple[list[tuple[int, int] | None], int, int]:
    """Parse ModernGL vertex format strings such as '3f 3f 2f' or '3f 3f 3f 3f 4f/i'."""
    s = fmt.strip()
    step_per_instance = 0
    if "/" in s:
        s, suffix = s.rsplit("/", 1)
        if suffix.strip() == "i":
            step_per_instance = 1
    items: list[tuple[int, int] | None] = []
    stride = 0
    for tok in s.split():
        m_pad = re.match(r"^(\d*)x(\d*)$", tok)
        if m_pad:
            cnt = int(m_pad.group(1) or "1")
            usz = int(m_pad.group(2) or "1")
            stride += cnt * usz
            continue
        m = re.match(r"^(\d*)([fi])(\d*)$", tok)
        if not m:
            raise ValueError(f"Unsupported vertex buffer format token {tok!r} in {fmt!r}")
        cnt = int(m.group(1) or "1")
        kind = m.group(2)
        if not (1 <= cnt <= 4):
            raise ValueError(f"Vertex attribute count must be 1..4 in {fmt!r}")
        fmt_code = cnt if kind == "f" else (10 + cnt)
        byte_sz = cnt * 4
        items.append((fmt_code, byte_sz))
        stride += byte_sz
    return items, stride, step_per_instance


class _MetalVertexArray:
    def __init__(self, ctx: MetalContext, program: _MetalProgram, content: list):
        self.mglo = _VALID_MGLO
        self._ctx = ctx
        self._prog = program
        self._buffers: list[_MetalBuffer] = []
        strides: list[int] = []
        steps: list[int] = []
        attr_locs: list[int] = []
        attr_bufs: list[int] = []
        attr_offsets: list[int] = []
        attr_formats: list[int] = []
        min_verts = None

        for b_idx, entry in enumerate(content):
            buf, fmt_str, *attr_names = entry
            parsed_items, stride, step_inst = _parse_buffer_format(fmt_str)
            if len(parsed_items) != len(attr_names):
                raise ValueError(f"Format {fmt_str!r} expects {len(parsed_items)} attribute names, got {len(attr_names)}")
            self._buffers.append(buf)
            strides.append(stride)
            steps.append(step_inst)
            if step_inst == 0 and stride > 0:
                vcount = buf.size // stride
                min_verts = vcount if min_verts is None else min(min_verts, vcount)
            off = 0
            for (fmt_code, byte_sz), aname in zip(parsed_items, attr_names):
                loc = program._attributes.get(aname)
                if loc is not None:
                    attr_locs.append(loc)
                    attr_bufs.append(b_idx)
                    attr_offsets.append(off)
                    attr_formats.append(fmt_code)
                off += byte_sz

        self._default_vertices = 0 if min_verts is None else int(min_verts)
        self._num_vbos = len(self._buffers)
        self._num_attrs = len(attr_locs)
        self._vbo_strides = (ctypes.c_int * max(1, self._num_vbos))(*(strides or [0]))
        self._vbo_steps = (ctypes.c_int * max(1, self._num_vbos))(*(steps or [0]))
        self._attr_locs = (ctypes.c_int * max(1, self._num_attrs))(*(attr_locs or [0]))
        self._attr_bufs = (ctypes.c_int * max(1, self._num_attrs))(*(attr_bufs or [0]))
        self._attr_offsets = (ctypes.c_int * max(1, self._num_attrs))(*(attr_offsets or [0]))
        self._attr_formats = (ctypes.c_int * max(1, self._num_attrs))(*(attr_formats or [0]))

    def render(self, mode: int | None = None, vertices: int = -1, *, first: int = 0, instances: int = 1):
        ctx = self._ctx
        fbo = ctx._active_fbo
        if fbo is None or not fbo._ptr:
            raise RuntimeError("No active framebuffer bound for Metal render()")
        prog = self._prog
        v_count = self._default_vertices if (vertices is None or vertices < 0) else int(vertices)
        inst_count = 1 if (instances is None or instances < 0) else int(instances)
        if v_count <= 0 or inst_count <= 0:
            return
        prim = gl.TRIANGLES if mode is None else int(mode)

        n_samp = len(prog._sampler_order)
        tex_ptrs = (ctypes.c_void_p * max(1, n_samp))()
        bound = ctx._bound_textures
        units = prog._sampler_units
        dummy_ptr = ctx._dummy_tex._ptr
        for idx, (sname, _, _) in enumerate(prog._sampler_order):
            t_obj = bound.get(units.get(sname, 0))
            tex_ptrs[idx] = t_obj._ptr if (t_obj is not None and t_obj._ptr) else dummy_ptr

        vbo_ptrs = (ctypes.c_void_p * max(1, self._num_vbos))()
        for idx, b_obj in enumerate(self._buffers):
            vbo_ptrs[idx] = b_obj._ptr

        vx, vy, vw, vh = ctx.viewport
        d_test = 1 if (ctx._enable_flags & gl.DEPTH_TEST) else 0
        b_en = 1 if (ctx._enable_flags & gl.BLEND) else 0
        s_rgb, d_rgb, s_a, d_a = ctx._blend_func
        err = ctypes.create_string_buffer(512)
        rc = ctx._lib.ashen_mtl_draw(
            ctx._ptr,
            fbo._ptr,
            prog._ptr,
            int(vx), int(vy), int(vw), int(vh),
            d_test, 1 if ctx.depth_mask else 0,
            b_en, int(s_rgb), int(d_rgb), int(s_a), int(d_a),
            prog._ubo_ctype, prog._ubo_size,
            n_samp, prog._vs_slots_arr, prog._fs_slots_arr, tex_ptrs,
            self._num_vbos, vbo_ptrs, self._vbo_strides, self._vbo_steps,
            self._num_attrs, self._attr_locs, self._attr_bufs, self._attr_offsets, self._attr_formats,
            prim, int(first), v_count, inst_count,
            err, 512,
        )
        if rc != 0:
            raise RuntimeError(err.value.decode("utf-8", errors="replace"))

    def release(self):
        self.mglo = _INVALID_MGLO
        self._buffers.clear()




class _MetalVideoWriter:
    def __init__(self, ctx: MetalContext, ptr: int):
        self._ctx = ctx
        self._ptr = ptr

    def append_fbo(self, fbo: _MetalFramebuffer, frame_index: int):
        if not self._ptr:
            raise RuntimeError("Metal video writer is already closed")
        err = ctypes.create_string_buffer(512)
        rc = self._ctx._lib.ashen_mtl_vid_append_fbo(self._ptr, fbo._ptr, int(frame_index), err, 512)
        if rc != 0:
            raise RuntimeError(err.value.decode("utf-8", errors="replace"))

    def close(self, *, abort: bool = False):
        if not self._ptr:
            return
        ptr = self._ptr
        self._ptr = None
        err = ctypes.create_string_buffer(512)
        rc = self._ctx._lib.ashen_mtl_vid_close(ptr, 1 if abort else 0, err, 512)
        if rc != 0 and not abort:
            raise RuntimeError(err.value.decode("utf-8", errors="replace"))


class MetalContext:
    """ModernGL-compatible standalone GPU context backed by macOS Metal.framework."""

    def __init__(self):
        self._lib = _load_bridge()
        err = ctypes.create_string_buffer(512)
        ptr = self._lib.ashen_mtl_ctx_create(err, 512)
        if not ptr:
            raise RuntimeError(f"Failed to create Metal GPU context: {err.value.decode('utf-8', errors='replace')}")
        self._ptr = ptr

        name_buf = ctypes.create_string_buffer(256)
        max_tex = ctypes.c_int(16384)
        max_samp = ctypes.c_int(4)
        self._lib.ashen_mtl_ctx_info(self._ptr, name_buf, 256, ctypes.byref(max_tex), ctypes.byref(max_samp))
        dev_name = name_buf.value.decode("utf-8", errors="replace") or "Apple Metal GPU"
        self.max_samples = int(max_samp.value)
        self.info = {
            "GL_VENDOR": "Apple Inc. (Metal)",
            "GL_RENDERER": f"{dev_name} (Metal)",
            "GL_VERSION": "Metal 3.0 (Ashen MSL 2.4)",
            "GL_MAX_TEXTURE_SIZE": int(max_tex.value),
            "GL_MAX_SAMPLES": int(max_samp.value),
        }
        self.mglo = _VALID_MGLO
        self.error = "GL_NO_ERROR"
        self.scissor = None
        self.depth_func = "<"
        self._enable_flags = 0
        self.depth_mask = True
        self._blend_func = (gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA)
        self.viewport = (0, 0, 1, 1)
        self._active_fbo: _MetalFramebuffer | None = None
        self._bound_textures: dict[int, _MetalTexture] = {}
        self._dummy_tex = self.texture((1, 1), 4, b"\xff\xff\xff\xff", alignment=1)

    @property
    def blend_func(self):
        return self._blend_func

    @blend_func.setter
    def blend_func(self, val):
        t = tuple(int(x) for x in val)
        if len(t) == 2:
            self._blend_func = (t[0], t[1], t[0], t[1])
        elif len(t) == 4:
            self._blend_func = t
        else:
            raise ValueError(f"blend_func expects 2 or 4 factors, got {val!r}")

    def enable(self, flags: int):
        self._enable_flags |= int(flags)

    def disable(self, flags: int):
        self._enable_flags &= ~int(flags)

    def enable_only(self, flags: int):
        self._enable_flags = int(flags)

    def clear(self, red: float = 0.0, green: float = 0.0, blue: float = 0.0, alpha: float = 0.0, depth: float = 1.0, viewport=None):
        if self._active_fbo is not None:
            self._active_fbo.clear(red, green, blue, alpha, depth, viewport=viewport)

    def program(self, *, vertex_shader: str, fragment_shader: str) -> _MetalProgram:
        vh = sha256(vertex_shader.encode("utf-8")).hexdigest()
        fh = sha256(fragment_shader.encode("utf-8")).hexdigest()
        pair_hash = sha256(f"{vh}:{fh}".encode("ascii")).hexdigest()
        manifest = _load_manifest()
        stem = manifest["by_glsl_sha256"].get(pair_hash)
        if stem is not None:
            pmeta = manifest["programs"][stem]
            metal_pkg = files("ashen_core").joinpath("shaders", "metal")
            vs_src = metal_pkg.joinpath(pmeta["vs_file"]).read_text(encoding="utf-8")
            fs_src = metal_pkg.joinpath(pmeta["fs_file"]).read_text(encoding="utf-8")
            spec = dict(pmeta, vs_src=vs_src, fs_src=fs_src)
        else:
            spec = _transpile_custom_glsl_pair(vertex_shader, fragment_shader, pair_hash)

        err = ctypes.create_string_buffer(1024)
        p_ptr = self._lib.ashen_mtl_prog_create(
            self._ptr,
            spec["vs_src"].encode("utf-8"),
            spec["vs_entry"].encode("utf-8"),
            1 if spec["vs_has_ubo"] else 0,
            spec["fs_src"].encode("utf-8"),
            spec["fs_entry"].encode("utf-8"),
            1 if spec["fs_has_ubo"] else 0,
            err,
            1024,
        )
        if not p_ptr:
            raise RuntimeError(f"Metal shader compile failed: {err.value.decode('utf-8', errors='replace')}")
        return _MetalProgram(self, p_ptr, spec)

    def buffer(self, data: bytes | bytearray | memoryview | None = None, *, reserve: int = 0, dynamic: bool = False) -> _MetalBuffer:
        if data is not None:
            raw = bytes(data)
            sz = len(raw)
            ptr = self._lib.ashen_mtl_buf_create(self._ptr, raw, sz)
        else:
            sz = max(0, int(reserve))
            ptr = self._lib.ashen_mtl_buf_create(self._ptr, None, sz)
        if not ptr:
            raise RuntimeError("Failed to allocate Metal buffer")
        return _MetalBuffer(self, ptr, sz)

    def vertex_array(self, program: _MetalProgram, content: list) -> _MetalVertexArray:
        return _MetalVertexArray(self, program, content)

    def texture(
        self,
        size: tuple[int, int],
        components: int,
        data: bytes | bytearray | memoryview | None = None,
        *,
        samples: int = 0,
        alignment: int = 1,
        dtype: str = "f1",
    ) -> _MetalTexture:
        w, h = int(size[0]), int(size[1])
        ch = int(components)
        if ch not in (1, 2, 3, 4):
            raise ValueError(f"components must be 1..4, got {ch}")
        if dtype not in _DTYPE_INFO:
            raise ValueError(f"Unsupported texture dtype {dtype!r}")
        dtype_code, np_dtype, alpha_one = _DTYPE_INFO[dtype]
        gpu_ch = 4 if ch == 3 else ch
        eff_samples = int(samples) if samples and samples > 1 else 1

        upload_bytes = None
        bytes_per_row = 0
        if data is not None and eff_samples == 1:
            raw = memoryview(data)
            raw_row = w * ch * dtype_code
            align = max(1, int(alignment))
            aligned_row = ((raw_row + align - 1) // align) * align
            if len(raw) == raw_row * h:
                arr = np.frombuffer(raw, dtype=np_dtype).reshape(h, w, ch)
            elif len(raw) >= aligned_row * h:
                rows = np.frombuffer(raw[: aligned_row * h], dtype=np.uint8).reshape(h, aligned_row)[:, :raw_row]
                arr = np.ascontiguousarray(rows).view(np_dtype).reshape(h, w, ch)
            else:
                raise ValueError(f"Texture data too short: got {len(raw)} bytes for {w}x{h}x{ch} ({dtype})")
            if ch == 3:
                rgba = np.empty((h, w, 4), dtype=np_dtype)
                rgba[:, :, :3] = arr
                rgba[:, :, 3] = alpha_one
                upload_bytes = rgba.tobytes()
            else:
                upload_bytes = np.ascontiguousarray(arr).tobytes()
            bytes_per_row = w * gpu_ch * dtype_code

        err = ctypes.create_string_buffer(512)
        ptr = self._lib.ashen_mtl_tex_create(
            self._ptr,
            w,
            h,
            gpu_ch,
            dtype_code,
            eff_samples,
            0,
            upload_bytes,
            bytes_per_row,
            err,
            512,
        )
        if not ptr:
            raise RuntimeError(err.value.decode("utf-8", errors="replace"))
        return _MetalTexture(self, ptr, (w, h), ch, dtype, eff_samples, False)

    def depth_texture(
        self,
        size: tuple[int, int],
        data: bytes | None = None,
        *,
        samples: int = 0,
        alignment: int = 4,
    ) -> _MetalTexture:
        w, h = int(size[0]), int(size[1])
        eff_samples = int(samples) if samples and samples > 1 else 1
        err = ctypes.create_string_buffer(512)
        ptr = self._lib.ashen_mtl_tex_create(self._ptr, w, h, 1, 4, eff_samples, 1, None, 0, err, 512)
        if not ptr:
            raise RuntimeError(err.value.decode("utf-8", errors="replace"))
        return _MetalTexture(self, ptr, (w, h), 1, "f4", eff_samples, True)

    def renderbuffer(self, size: tuple[int, int], components: int = 4, *, samples: int = 0, dtype: str = "f1") -> _MetalTexture:
        return self.texture(size, components, None, samples=samples, dtype=dtype)

    def depth_renderbuffer(self, size: tuple[int, int], *, samples: int = 0) -> _MetalTexture:
        return self.depth_texture(size, samples=samples)

    def framebuffer(self, color_attachments=(), depth_attachment: _MetalTexture | None = None) -> _MetalFramebuffer:
        cols = list(color_attachments) if not isinstance(color_attachments, _MetalTexture) else [color_attachments]
        c0 = cols[0] if cols else None
        ref = c0 or depth_attachment
        if ref is None:
            raise ValueError("Framebuffer requires at least one color or depth attachment")
        ptr = self._lib.ashen_mtl_fbo_create(
            c0._ptr if c0 is not None else None,
            depth_attachment._ptr if depth_attachment is not None else None,
            ref.width,
            ref.height,
            ref.samples,
        )
        return _MetalFramebuffer(self, ptr, ref.size, ref.samples, c0, depth_attachment)

    def simple_framebuffer(self, size: tuple[int, int], components: int = 4, *, samples: int = 0, dtype: str = "f1") -> _MetalFramebuffer:
        eff_samples = int(samples) if samples and samples > 1 else 1
        col = self.texture(size, components, None, samples=eff_samples, dtype=dtype)
        dep = None
        try:
            dep = self.depth_renderbuffer(size, samples=eff_samples)
            ptr = self._lib.ashen_mtl_fbo_create(col._ptr, dep._ptr, col.width, col.height, eff_samples)
            return _MetalFramebuffer(self, ptr, col.size, eff_samples, col, dep, owned_attachments=(col, dep))
        except BaseException:
            if dep is not None:
                dep.release()
            col.release()
            raise

    def open_video_writer(
        self,
        output_path: str | Path,
        codec: str,
        width: int,
        height: int,
        fps: float,
        crf: int,
    ) -> _MetalVideoWriter:
        err = ctypes.create_string_buffer(512)
        ptr = self._lib.ashen_mtl_vid_open(
            self._ptr,
            str(output_path).encode("utf-8"),
            str(codec).encode("utf-8"),
            int(width),
            int(height),
            float(fps),
            int(crf),
            err,
            512,
        )
        if not ptr:
            raise RuntimeError(err.value.decode("utf-8", errors="replace"))
        return _MetalVideoWriter(self, ptr)

    def copy_framebuffer(self, dst: _MetalFramebuffer, src: _MetalFramebuffer):
        err = ctypes.create_string_buffer(512)
        rc = self._lib.ashen_mtl_fbo_copy(self._ptr, dst._ptr, src._ptr, err, 512)
        if rc != 0:
            raise RuntimeError(err.value.decode("utf-8", errors="replace"))

    def release(self):
        if getattr(self, "_dummy_tex", None) is not None:
            self._dummy_tex.release()
            self._dummy_tex = None
        self._bound_textures.clear()
        self._active_fbo = None
        self.mglo = _INVALID_MGLO
        if getattr(self, "_ptr", None):
            self._lib.ashen_mtl_ctx_release(self._ptr)
            self._ptr = None
