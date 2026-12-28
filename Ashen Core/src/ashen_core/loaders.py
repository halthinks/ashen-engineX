# Added in 2026 by halthinks (ashen-engineX 0.2.9): hardened OBJ, STL, binary glTF 2.0 (GLB + TANGENT VEC4 + TEXCOORD_1 + KHR_texture_transform + KHR_materials_clearcoat + KHR_materials_emissive_strength + KHR_materials_ior + KHR_materials_transmission + KHR_materials_sheen + KHR_materials_specular + KHR_lights_punctual), and HDR (.hdr / .exr) loaders.
"""Native 3D mesh and HDR environment map loaders for Ashen Core (OBJ, STL, GLB, HDR, EXR)."""
from __future__ import annotations

import base64
from dataclasses import replace as _dc_replace
import binascii
import io
import json
import math
from pathlib import Path
import re
import struct
import zlib

import numpy as np
from PIL import Image, UnidentifiedImageError

from ._gltf_codecs import decode_draco_primitive, decode_meshopt_buffer_views
from .scene import (
    MAX_ENV_RADIANCE,
    MAX_TEXTURE_DIMENSION,
    EnvironmentMap,
    Material,
    Mesh,
    PunctualLight,
    TextureMap,
    UVTransform,
)

MAX_ASSET_FILE_BYTES = 256 * 1024 * 1024  # 256 MiB
MAX_DATA_URI_CHARS = 64 * 1024 * 1024     # 64 MiB
MAX_HDR_HEADER_BYTES = 64 * 1024          # 64 KiB
MAX_EXR_ATTR_NAME_BYTES = 256
MAX_EXR_ATTRIBUTES = 256
MAX_OBJ_LINES = 5_000_000
MAX_MESH_VERTICES = 10_000_000
MAX_GLTF_ACCESSOR_ELEMENTS = 10_000_000
MAX_GLTF_DEPTH = 64
MAX_GLTF_VISITS = 100_000
MAX_GLTF_LIGHTS = 1024
_ALLOWED_GLTF_IMAGE_FORMATS = frozenset({"PNG", "JPEG", "WEBP", "BMP", "TGA"})
SUPPORTED_GLTF_EXTENSIONS = frozenset({
    "KHR_texture_transform",
    "KHR_materials_clearcoat",
    "KHR_materials_emissive_strength",
    "KHR_materials_ior",
    "KHR_materials_transmission",
    "KHR_materials_sheen",
    "KHR_materials_specular",
    "KHR_materials_volume",
    "KHR_materials_unlit",
    "KHR_materials_iridescence",
    "KHR_materials_anisotropy",
    "KHR_materials_dispersion",
    "KHR_materials_diffuse_transmission",
    "KHR_lights_punctual",
    "EXT_meshopt_compression",
    "KHR_draco_mesh_compression",
})


class GlbAsset(list):
    """List of (Mesh, Material) pairs returned by load_glb(), with parsed KHR_lights_punctual lights on .lights."""

    def __init__(self, iterable=(), *, lights: tuple[PunctualLight, ...] = ()):
        super().__init__(iterable)
        self.lights: tuple[PunctualLight, ...] = tuple(lights)

_EXR_MAGIC = 20000630
_EXR_UNSUPPORTED_FLAGS = 0x200 | 0x800 | 0x1000  # tiled | deep | multipart
_EXR_PIXEL_BYTES = {0: 4, 1: 2, 2: 4}
_EXR_PIXEL_DTYPE = {0: np.dtype("<u4"), 1: np.dtype("<f2"), 2: np.dtype("<f4")}
_HDR_RES_RE = re.compile(r"^([+-][XY])\s+(\d+)\s+([+-][XY])\s+(\d+)$")


def _read_bounded_bytes(path: str | Path, max_bytes: int = MAX_ASSET_FILE_BYTES) -> bytes:
    p = Path(path)
    size = p.stat().st_size
    if size > max_bytes:
        raise ValueError(f"Asset file exceeds maximum allowed size ({size} > {max_bytes}): {path}")
    data = p.read_bytes()
    if len(data) > max_bytes:
        raise ValueError(f"Asset file exceeds maximum allowed size ({len(data)} > {max_bytes}): {path}")
    return data


def _rgb_float_to_hex(rgb) -> str:
    if len(rgb) < 3:
        raise ValueError("RGB sequence must have at least 3 channels")
    vals = []
    for c in rgb[:3]:
        fc = float(c)
        if not math.isfinite(fc):
            raise ValueError("Material color channel must be finite")
        vals.append(int(round(max(0.0, min(1.0, fc)) * 255.0)))
    return f"#{vals[0]:02x}{vals[1]:02x}{vals[2]:02x}"


def _linear_rgb_to_hex(rgb) -> str:
    if len(rgb) < 3:
        raise ValueError("RGB sequence must have at least 3 channels")
    vals = []
    for c in rgb[:3]:
        fc = float(c)
        if not math.isfinite(fc):
            raise ValueError("Material color channel must be finite")
        cl = max(0.0, min(1.0, fc))
        srgb = 12.92 * cl if cl <= 0.0031308 else (1.055 * (cl ** (1.0 / 2.4)) - 0.055)
        vals.append(int(round(max(0.0, min(1.0, srgb)) * 255.0)))
    return f"#{vals[0]:02x}{vals[1]:02x}{vals[2]:02x}"


def load_hdr(path: str | Path) -> EnvironmentMap:
    """Load a Radiance RGBE (.hdr / .pic) equirectangular environment map into an EnvironmentMap."""
    data = _read_bounded_bytes(path)
    if len(data) < 16:
        raise ValueError(f"Truncated Radiance HDR file: {path}")

    search_limit = min(len(data), MAX_HDR_HEADER_BYTES)
    head_window = data[:search_limit]
    sep_nn = head_window.find(b"\n\n")
    sep_rn = head_window.find(b"\r\n\r\n")
    if sep_nn == -1 and sep_rn == -1:
        raise ValueError(f"Radiance HDR missing blank header terminator within {MAX_HDR_HEADER_BYTES} bytes: {path}")
    if sep_nn != -1 and (sep_rn == -1 or sep_nn < sep_rn):
        hdr_end = sep_nn
        pos = sep_nn + 2
    else:
        hdr_end = sep_rn
        pos = sep_rn + 4

    header_text = data[:hdr_end].decode("ascii", errors="replace")
    header_lines = [ln.strip() for ln in header_text.splitlines() if ln.strip()]
    if not header_lines:
        raise ValueError(f"Empty Radiance HDR header: {path}")

    has_magic = header_lines[0].startswith("#?RADIANCE") or header_lines[0].startswith("#?RGBE") or header_lines[0].startswith("#?")
    fmt = None
    for ln in header_lines:
        if ln.startswith("FORMAT="):
            fmt = ln.split("=", 1)[1].strip()
    if fmt is not None and fmt != "32-bit_rle_rgbe":
        raise ValueError(f"Unsupported Radiance HDR FORMAT={fmt!r}; expected '32-bit_rle_rgbe'")
    if not has_magic and fmt != "32-bit_rle_rgbe":
        raise ValueError(f"Not a valid Radiance RGBE (.hdr) file: {path}")

    res_nl = data.find(b"\n", pos, min(len(data), pos + 256))
    if res_nl == -1:
        raise ValueError("Radiance HDR missing resolution line")
    res_line = data[pos:res_nl].decode("ascii", errors="replace").strip()
    pos = res_nl + 1

    m = _HDR_RES_RE.match(res_line)
    if not m:
        raise ValueError(f"Invalid Radiance HDR resolution line: {res_line!r}")
    ax0, n0_s, ax1, n1_s = m.groups()
    if ax0[1] == ax1[1]:
        raise ValueError(f"Radiance HDR resolution axes must differ: {res_line!r}")
    n0, n1 = int(n0_s), int(n1_s)
    # n0 is the number of scanlines (major axis), n1 is pixels per scanline (minor axis)
    if not (1 <= n0 <= MAX_TEXTURE_DIMENSION and 1 <= n1 <= MAX_TEXTURE_DIMENSION):
        raise ValueError(f"HDR dimensions {n1}x{n0} exceed supported range 1..{MAX_TEXTURE_DIMENSION}")

    scan_rgbe = np.empty((n0, n1, 4), dtype=np.uint8)
    for row in range(n0):
        if pos + 4 > len(data):
            raise ValueError(f"Truncated HDR scanline {row}/{n0}")
        b0, b1, b2, b3 = data[pos], data[pos + 1], data[pos + 2], data[pos + 3]
        if 8 <= n1 <= 0x7FFF and b0 == 2 and b1 == 2 and (b2 & 0x80) == 0:
            scan_w = (b2 << 8) | b3
            if scan_w != n1:
                raise ValueError(f"HDR RLE scanline width mismatch ({scan_w} != {n1})")
            pos += 4
            for ch in range(4):
                col = 0
                while col < n1:
                    if pos >= len(data):
                        raise ValueError("Truncated HDR RLE stream")
                    code = data[pos]
                    pos += 1
                    if code == 0:
                        raise ValueError("Invalid zero run length in HDR RLE stream")
                    if code > 128:
                        count = code - 128
                        if pos >= len(data) or col + count > n1:
                            raise ValueError("HDR RLE run overflows scanline bounds")
                        scan_rgbe[row, col:col + count, ch] = data[pos]
                        pos += 1
                        col += count
                    else:
                        count = code
                        if pos + count > len(data) or col + count > n1:
                            raise ValueError("HDR RLE literal span overflows scanline bounds")
                        scan_rgbe[row, col:col + count, ch] = np.frombuffer(
                            data, dtype=np.uint8, count=count, offset=pos
                        )
                        pos += count
                        col += count
        else:
            if b0 == 1 and b1 == 1 and b2 == 1:
                raise ValueError("Legacy 1,1,1 Radiance RLE format is not supported")
            need = n1 * 4
            if pos + need > len(data):
                raise ValueError(f"Truncated uncompressed HDR scanline {row}/{n0}")
            scan_rgbe[row] = np.frombuffer(data, dtype=np.uint8, count=need, offset=pos).reshape(n1, 4)
            pos += need

    if ax0[1] == "X":
        # Transpose X-major to Y-major (top-down, left-to-right)
        scan_rgbe = np.transpose(scan_rgbe, (1, 0, 2))
        y_sign, x_sign = ax1[0], ax0[0]
    else:
        y_sign, x_sign = ax0[0], ax1[0]

    if y_sign == "+":
        scan_rgbe = scan_rgbe[::-1]
    if x_sign == "-":
        scan_rgbe = scan_rgbe[:, ::-1]

    exp = scan_rgbe[:, :, 3].astype(np.int32)
    safe_exp = np.where(exp > 0, exp - 136, 0)
    scale = np.where(exp > 0, np.ldexp(1.0, safe_exp), 0.0)
    rgb64 = scan_rgbe[:, :, :3].astype(np.float64) * scale[:, :, None]
    rgb32 = np.clip(rgb64, 0.0, MAX_ENV_RADIANCE).astype(np.float32)
    return EnvironmentMap.from_array(rgb32)


def _read_exr_cstring(buf: bytes, pos: int, max_len: int = MAX_EXR_ATTR_NAME_BYTES) -> tuple[str, int]:
    end = buf.find(0, pos, min(len(buf), pos + max_len + 1))
    if end == -1:
        raise ValueError("Untruncated or oversized string in OpenEXR header")
    return buf[pos:end].decode("ascii", errors="strict"), end + 1


def _exr_rle_decompress(chunk: bytes, expected_len: int) -> bytes:
    out = bytearray()
    pos = 0
    n = len(chunk)
    while pos < n:
        count = struct.unpack_from("<b", chunk, pos)[0]
        pos += 1
        if count < 0:
            lit = -count
            if pos + lit > n or len(out) + lit > expected_len:
                raise ValueError("OpenEXR RLE literal span exceeds block bounds")
            out.extend(chunk[pos:pos + lit])
            pos += lit
        else:
            rep = count + 1
            if pos >= n or len(out) + rep > expected_len:
                raise ValueError("OpenEXR RLE run exceeds block bounds")
            out.extend(bytes([chunk[pos]]) * rep)
            pos += 1
    if len(out) != expected_len:
        raise ValueError(f"OpenEXR RLE decoded length {len(out)} != expected {expected_len}")
    return bytes(out)


def _exr_unpredict_and_reorder(decomp: bytes) -> bytes:
    t = np.frombuffer(decomp, dtype=np.uint8)
    if len(t) == 0:
        return b""
    if len(t) > 1:
        deltas = t[1:].astype(np.int32) - 128
        pred = np.empty_like(t)
        pred[0] = t[0]
        pred[1:] = ((int(t[0]) + np.cumsum(deltas)) & 0xFF).astype(np.uint8)
    else:
        pred = t.copy()
    half = (len(pred) + 1) // 2
    out = np.empty_like(pred)
    out[0::2] = pred[:half]
    out[1::2] = pred[half:]
    return out.tobytes()


def load_exr(path: str | Path) -> EnvironmentMap:
    """Load a single-part scanline OpenEXR v2 (.exr) HDR image (NO/RLE/ZIPS/ZIP, HALF/FLOAT/UINT) into an EnvironmentMap."""
    data = _read_bounded_bytes(path)
    if len(data) < 32:
        raise ValueError(f"Truncated OpenEXR file: {path}")
    magic, ver_flags = struct.unpack_from("<II", data, 0)
    if magic != _EXR_MAGIC:
        raise ValueError(f"Not a valid OpenEXR (.exr) file: {path}")
    if (ver_flags & 0xFF) != 2:
        raise ValueError(f"Unsupported OpenEXR version {ver_flags & 0xFF}; expected 2")
    if ver_flags & _EXR_UNSUPPORTED_FLAGS:
        raise ValueError("Only single-part scanline OpenEXR v2 files are supported (tiled/deep/multipart rejected)")

    pos = 8
    channels: list[tuple[str, int]] | None = None
    compression: int | None = None
    data_window: tuple[int, int, int, int] | None = None
    attr_count = 0

    while True:
        if pos >= len(data):
            raise ValueError("Truncated OpenEXR attribute table")
        if data[pos] == 0:
            pos += 1
            break
        attr_count += 1
        if attr_count > MAX_EXR_ATTRIBUTES:
            raise ValueError(f"OpenEXR attribute count exceeds limit {MAX_EXR_ATTRIBUTES}")
        attr_name, pos = _read_exr_cstring(data, pos)
        attr_type, pos = _read_exr_cstring(data, pos)
        if pos + 4 > len(data):
            raise ValueError(f"Truncated OpenEXR attribute size for {attr_name!r}")
        attr_size = struct.unpack_from("<i", data, pos)[0]
        pos += 4
        if attr_size < 0 or pos + attr_size > len(data):
            raise ValueError(f"Invalid OpenEXR attribute size {attr_size} for {attr_name!r}")
        payload = data[pos:pos + attr_size]
        pos += attr_size

        if attr_name == "channels":
            if attr_type != "chlist" or attr_size < 1:
                raise ValueError("Invalid OpenEXR channels attribute")
            ch_list: list[tuple[str, int]] = []
            cpos = 0
            while cpos < len(payload):
                if payload[cpos] == 0:
                    cpos += 1
                    break
                ch_name, cpos = _read_exr_cstring(payload, cpos)
                if cpos + 16 > len(payload):
                    raise ValueError("Truncated OpenEXR channel descriptor")
                pix_type, _plinear, x_samp, y_samp = struct.unpack_from("<iB3xii", payload, cpos)
                cpos += 16
                if pix_type not in _EXR_PIXEL_BYTES:
                    raise ValueError(f"Unsupported OpenEXR channel pixelType {pix_type}")
                if x_samp != 1 or y_samp != 1:
                    raise ValueError("Subsampled OpenEXR channels are not supported")
                ch_list.append((ch_name, pix_type))
            if not ch_list:
                raise ValueError("OpenEXR channel list is empty")
            channels = ch_list
        elif attr_name == "compression":
            if attr_type != "compression" or len(payload) != 1:
                raise ValueError("Invalid OpenEXR compression attribute")
            compression = payload[0]
            if compression not in (0, 1, 2, 3):
                raise ValueError(
                    f"Unsupported OpenEXR compression {compression}; supported: NO (0), RLE (1), ZIPS (2), ZIP (3)"
                )
        elif attr_name == "dataWindow":
            if attr_type != "box2i" or len(payload) != 16:
                raise ValueError("Invalid OpenEXR dataWindow attribute")
            data_window = struct.unpack("<iiii", payload)
        elif attr_name == "lineOrder":
            if attr_type != "lineOrder" or len(payload) != 1 or payload[0] not in (0, 1, 2):
                raise ValueError("Invalid OpenEXR lineOrder attribute")

    if channels is None or compression is None or data_window is None:
        raise ValueError("OpenEXR missing required channels, compression, or dataWindow header attributes")

    x_min, y_min, x_max, y_max = data_window
    width = x_max - x_min + 1
    height = y_max - y_min + 1
    if not (1 <= width <= MAX_TEXTURE_DIMENSION and 1 <= height <= MAX_TEXTURE_DIMENSION):
        raise ValueError(f"OpenEXR dimensions {width}x{height} must lie in 1..{MAX_TEXTURE_DIMENSION}")

    ch_lookup = {name: idx for idx, (name, _) in enumerate(channels)}
    ch_lower = {name.lower(): idx for idx, (name, _) in enumerate(channels)}
    if all(c in ch_lookup for c in ("R", "G", "B")):
        rgb_indices = (ch_lookup["R"], ch_lookup["G"], ch_lookup["B"])
    elif all(c in ch_lower for c in ("r", "g", "b")):
        rgb_indices = (ch_lower["r"], ch_lower["g"], ch_lower["b"])
    elif "y" in ch_lower:
        yi = ch_lower["y"]
        rgb_indices = (yi, yi, yi)
    else:
        raise ValueError(f"OpenEXR must contain R/G/B (or Y) channels; found {[c[0] for c in channels]}")

    lines_per_block = 16 if compression == 3 else 1
    num_blocks = (height + lines_per_block - 1) // lines_per_block
    if pos + num_blocks * 8 > len(data):
        raise ValueError("Truncated OpenEXR scanline offset table")
    offsets = struct.unpack_from(f"<{num_blocks}Q", data, pos)

    bytes_per_line = width * sum(_EXR_PIXEL_BYTES[pt] for _, pt in channels)
    out_rgb = np.empty((height, width, 3), dtype=np.float32)
    seen_rows = np.zeros(height, dtype=bool)

    for blk_off in offsets:
        if blk_off < pos + num_blocks * 8 or blk_off + 8 > len(data):
            raise ValueError(f"Invalid OpenEXR scanline block offset {blk_off}")
        y_coord, packed_size = struct.unpack_from("<ii", data, blk_off)
        if not (y_min <= y_coord <= y_max):
            raise ValueError(f"OpenEXR scanline y={y_coord} outside dataWindow [{y_min}, {y_max}]")
        block_lines = min(lines_per_block, y_max - y_coord + 1)
        raw_size = block_lines * bytes_per_line
        if packed_size <= 0 or packed_size > raw_size or blk_off + 8 + packed_size > len(data):
            raise ValueError(f"Invalid OpenEXR scanline block packed_size {packed_size} (expected <= {raw_size})")
        chunk = data[blk_off + 8 : blk_off + 8 + packed_size]

        if compression == 0 or packed_size == raw_size:
            if packed_size != raw_size:
                raise ValueError("Uncompressed OpenEXR block size mismatch")
            raw_block = chunk
        elif compression in (2, 3):
            try:
                dobj = zlib.decompressobj()
                decomp = dobj.decompress(chunk, raw_size + 1)
                if not dobj.eof:
                    decomp += dobj.flush(max(1, raw_size + 1 - len(decomp)))
            except zlib.error as exc:
                raise ValueError(f"Invalid OpenEXR ZIP data: {exc}") from exc
            if len(decomp) != raw_size or not dobj.eof:
                raise ValueError(f"OpenEXR ZIP decompressed size mismatch (expected {raw_size})")
            raw_block = _exr_unpredict_and_reorder(decomp)
        else:
            decomp = _exr_rle_decompress(chunk, raw_size)
            raw_block = _exr_unpredict_and_reorder(decomp)

        b_cursor = 0
        for ly in range(block_lines):
            row_idx = (y_coord - y_min) + ly
            if seen_rows[row_idx]:
                raise ValueError(f"Duplicate OpenEXR scanline y={y_coord + ly}")
            seen_rows[row_idx] = True
            decoded_ch: dict[int, np.ndarray] = {}
            for ch_idx, (_ch_name, pix_type) in enumerate(channels):
                ch_bytes = width * _EXR_PIXEL_BYTES[pix_type]
                if ch_idx in rgb_indices:
                    decoded_ch[ch_idx] = np.frombuffer(
                        raw_block, dtype=_EXR_PIXEL_DTYPE[pix_type], count=width, offset=b_cursor
                    ).astype(np.float32)
                b_cursor += ch_bytes
            for c_out, ch_idx in enumerate(rgb_indices):
                out_rgb[row_idx, :, c_out] = decoded_ch[ch_idx]

    if not seen_rows.all():
        raise ValueError("OpenEXR missing one or more scanlines in dataWindow")
    if not np.isfinite(out_rgb).all():
        raise ValueError("OpenEXR contains non-finite (NaN or Inf) radiance values")
    if float(out_rgb.min()) < -0.1:
        raise ValueError("OpenEXR contains negative radiance values (< -0.1)")
    clamped = np.clip(out_rgb, 0.0, MAX_ENV_RADIANCE).astype(np.float32)
    return EnvironmentMap.from_array(clamped)


def load_environment(path: str | Path) -> EnvironmentMap:
    """Load a Radiance RGBE (.hdr / .pic) or OpenEXR (.exr) equirectangular environment map."""
    p = Path(path)
    head = _read_bounded_bytes(p, max_bytes=MAX_ASSET_FILE_BYTES)[:16]
    if len(head) >= 4 and struct.unpack_from("<I", head, 0)[0] == _EXR_MAGIC:
        return load_exr(p)
    if head.startswith(b"#?") or b"FORMAT=32-bit_rle_rgbe" in head:
        return load_hdr(p)
    ext = p.suffix.lower()
    if ext == ".exr":
        return load_exr(p)
    if ext in (".hdr", ".pic", ".rgbe"):
        return load_hdr(p)
    raise ValueError(f"Unsupported HDR environment map format for {path} (expected .hdr or .exr)")


def _mesh_from_indexed(
    positions: np.ndarray,
    indices: np.ndarray | None,
    normals: np.ndarray | None = None,
    *,
    uvs: np.ndarray | None = None,
    uvs1: np.ndarray | None = None,
    tangents: np.ndarray | None = None,
    scale: float = 1.0,
    center: bool = False,
) -> Mesh:
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(float(scale)) or float(scale) <= 0.0:
        raise ValueError(f"scale must be finite and positive, got {scale!r}")
    pos = np.asarray(positions, dtype=np.float32)
    if pos.ndim != 2 or pos.shape[1] != 3 or len(pos) == 0:
        raise ValueError("positions must be non-empty N×3 array")
    if not np.all(np.isfinite(pos)):
        raise ValueError("positions contain non-finite (NaN/Inf) values")

    nrm_src = None
    if normals is not None:
        nrm_src = np.asarray(normals, dtype=np.float32)
        if nrm_src.shape != pos.shape:
            raise ValueError(f"normals shape {nrm_src.shape} must match positions shape {pos.shape}")
        if not np.all(np.isfinite(nrm_src)):
            raise ValueError("normals contain non-finite (NaN/Inf) values")

    uv_src = None
    if uvs is not None:
        uv_src = np.asarray(uvs, dtype=np.float32)
        if uv_src.ndim != 2 or uv_src.shape != (len(pos), 2):
            raise ValueError(f"uvs shape {uv_src.shape} must be ({len(pos)}, 2)")
        if not np.all(np.isfinite(uv_src)):
            raise ValueError("uvs contain non-finite (NaN/Inf) values")

    uv1_src = None
    if uvs1 is not None:
        uv1_src = np.asarray(uvs1, dtype=np.float32)
        if uv1_src.ndim != 2 or uv1_src.shape != (len(pos), 2):
            raise ValueError(f"uvs1 shape {uv1_src.shape} must be ({len(pos)}, 2)")
        if not np.all(np.isfinite(uv1_src)):
            raise ValueError("uvs1 contain non-finite (NaN/Inf) values")

    tan_src = None
    if tangents is not None:
        tan_src = np.asarray(tangents, dtype=np.float32)
        if tan_src.ndim != 2 or tan_src.shape != (len(pos), 4):
            raise ValueError(f"tangents shape {tan_src.shape} must be ({len(pos)}, 4)")
        if not np.all(np.isfinite(tan_src)):
            raise ValueError("tangents contain non-finite (NaN/Inf) values")

    if center:
        lo, hi = pos.min(axis=0), pos.max(axis=0)
        pos = pos - 0.5 * (lo + hi)
    if scale != 1.0:
        pos = pos * float(scale)
        if not np.all(np.isfinite(pos)):
            raise ValueError("scaled positions overflowed")

    if indices is not None:
        raw_idx = np.asarray(indices)
        if raw_idx.dtype == np.bool_ or not np.issubdtype(raw_idx.dtype, np.integer):
            raise ValueError(f"triangle indices must have integer dtype, got {raw_idx.dtype}")
        idx = raw_idx.astype(np.int64, copy=False).reshape(-1)
        if len(idx) == 0 or len(idx) % 3 != 0:
            raise ValueError("triangle indices must be non-empty and divisible by 3")
        if len(idx) > MAX_MESH_VERTICES:
            raise ValueError(f"expanded triangle vertex count {len(idx)} exceeds limit {MAX_MESH_VERTICES}")
        if int(idx.min()) < 0 or int(idx.max()) >= len(pos):
            raise ValueError(f"triangle index out of range [0, {len(pos)})")
        tri_pos = pos[idx]
        nrm = nrm_src[idx] if nrm_src is not None else None
        tri_uv = uv_src[idx] if uv_src is not None else None
        tri_uv1 = uv1_src[idx] if uv1_src is not None else None
        tri_tan = tan_src[idx] if tan_src is not None else None
    else:
        if len(pos) % 3 != 0:
            raise ValueError("unindexed triangle positions must be divisible by 3")
        if len(pos) > MAX_MESH_VERTICES:
            raise ValueError(f"triangle vertex count {len(pos)} exceeds limit {MAX_MESH_VERTICES}")
        tri_pos = pos
        nrm = nrm_src
        tri_uv = uv_src
        tri_uv1 = uv1_src
        tri_tan = tan_src

    if nrm is None:
        tris = tri_pos.reshape(-1, 3, 3).astype(np.float64)
        face_n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        lengths = np.linalg.norm(face_n, axis=1, keepdims=True)
        valid = np.isfinite(lengths[:, 0]) & (lengths[:, 0] > 1e-10)
        if not np.all(valid):
            tris_f32 = tri_pos.reshape(-1, 3, 3)[valid]
            face_n = face_n[valid]
            lengths = lengths[valid]
            if len(tris_f32) == 0:
                raise ValueError("mesh contains only degenerate triangles")
            tri_pos = tris_f32.reshape(-1, 3)
            if tri_uv is not None:
                tri_uv = tri_uv.reshape(-1, 3, 2)[valid].reshape(-1, 2)
            if tri_uv1 is not None:
                tri_uv1 = tri_uv1.reshape(-1, 3, 2)[valid].reshape(-1, 2)
            if tri_tan is not None:
                tri_tan = tri_tan.reshape(-1, 3, 4)[valid].reshape(-1, 4)
        face_n = (face_n / lengths).astype(np.float32)
        nrm = np.repeat(face_n, 3, axis=0)
    else:
        lens = np.linalg.norm(nrm.astype(np.float64), axis=1, keepdims=True)
        bad = (~np.isfinite(lens[:, 0])) | (lens[:, 0] < 1e-8)
        if np.any(bad):
            nrm = nrm.copy()
            nrm[bad] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            lens = np.linalg.norm(nrm.astype(np.float64), axis=1, keepdims=True)
        nrm = (nrm.astype(np.float64) / lens).astype(np.float32)

    return Mesh(
        tri_pos.astype(np.float32),
        nrm.astype(np.float32),
        tri_uv.astype(np.float32) if tri_uv is not None else None,
        tri_uv1.astype(np.float32) if tri_uv1 is not None else None,
        tri_tan.astype(np.float32) if tri_tan is not None else None,
    )


def _resolve_obj_index(raw_tok: str, count: int, kind: str) -> int:
    try:
        idx = int(raw_tok)
    except ValueError as exc:
        raise ValueError(f"Invalid OBJ {kind} index {raw_tok!r}") from exc
    if idx == 0:
        raise ValueError(f"OBJ {kind} index cannot be 0")
    resolved = idx - 1 if idx > 0 else count + idx
    if not (0 <= resolved < count):
        raise ValueError(f"OBJ {kind} index {idx} out of range for {count} defined elements")
    return resolved


def load_obj(path: str | Path, *, scale: float = 1.0, center: bool = False) -> Mesh:
    """Load a Wavefront .obj file into an Ashen Core Mesh (preserving vt UVs and vn normals when present)."""
    raw_bytes = _read_bounded_bytes(path)
    lines = raw_bytes.decode("utf-8", errors="ignore").splitlines()
    if len(lines) > MAX_OBJ_LINES:
        raise ValueError(f"OBJ line count {len(lines)} exceeds limit {MAX_OBJ_LINES}")

    verts: list[tuple[float, float, float]] = []
    vtcoords: list[tuple[float, float]] = []
    vnorms: list[tuple[float, float, float]] = []
    out_pos: list[tuple[float, float, float]] = []
    out_uv: list[tuple[float, float]] = []
    out_nrm: list[tuple[float, float, float]] = []
    has_all_normals = True
    has_all_uvs = True

    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        tag = parts[0]
        if tag == "v" and len(parts) >= 4:
            xyz = (float(parts[1]), float(parts[2]), float(parts[3]))
            if not all(math.isfinite(c) for c in xyz):
                raise ValueError("OBJ vertex contains non-finite coordinates")
            verts.append(xyz)
        elif tag == "vt" and len(parts) >= 3:
            uv = (float(parts[1]), 1.0 - float(parts[2]))
            if not all(math.isfinite(c) for c in uv):
                raise ValueError("OBJ texture coordinate contains non-finite values")
            vtcoords.append(uv)
        elif tag == "vn" and len(parts) >= 4:
            nxyz = (float(parts[1]), float(parts[2]), float(parts[3]))
            if not all(math.isfinite(c) for c in nxyz):
                raise ValueError("OBJ vertex normal contains non-finite coordinates")
            vnorms.append(nxyz)
        elif tag == "f":
            if len(parts) < 4:
                raise ValueError("OBJ face requires at least 3 vertices")
            face_v: list[int] = []
            face_vt: list[int | None] = []
            face_vn: list[int | None] = []
            for tok in parts[1:]:
                comps = tok.split("/")
                if not comps[0]:
                    raise ValueError(f"OBJ face token missing vertex index: {tok!r}")
                face_v.append(_resolve_obj_index(comps[0], len(verts), "vertex"))
                if len(comps) >= 2 and comps[1]:
                    face_vt.append(_resolve_obj_index(comps[1], len(vtcoords), "texcoord"))
                else:
                    face_vt.append(None)
                    has_all_uvs = False
                if len(comps) >= 3 and comps[2]:
                    face_vn.append(_resolve_obj_index(comps[2], len(vnorms), "normal"))
                else:
                    face_vn.append(None)
                    has_all_normals = False
            added_verts = (len(face_v) - 2) * 3
            if len(out_pos) + added_verts > MAX_MESH_VERTICES:
                raise ValueError(f"OBJ expanded vertex count exceeds limit {MAX_MESH_VERTICES}")
            for k in range(1, len(face_v) - 1):
                for idx_v, idx_vt, idx_n in (
                    (face_v[0], face_vt[0], face_vn[0]),
                    (face_v[k], face_vt[k], face_vn[k]),
                    (face_v[k + 1], face_vt[k + 1], face_vn[k + 1]),
                ):
                    out_pos.append(verts[idx_v])
                    if idx_vt is not None:
                        out_uv.append(vtcoords[idx_vt])
                    if idx_n is not None:
                        out_nrm.append(vnorms[idx_n])

    if not out_pos:
        raise ValueError(f"OBJ file contains no faces: {path}")
    pos = np.asarray(out_pos, dtype=np.float32)
    nrm = np.asarray(out_nrm, dtype=np.float32) if (has_all_normals and len(out_nrm) == len(out_pos)) else None
    uvs = np.asarray(out_uv, dtype=np.float32) if (has_all_uvs and len(out_uv) == len(out_pos)) else None
    return _mesh_from_indexed(pos, None, nrm, uvs=uvs, scale=scale, center=center)


def load_stl(path: str | Path, *, scale: float = 1.0, center: bool = False) -> Mesh:
    """Load a binary or ASCII .stl mesh file into an Ashen Core Mesh."""
    data = _read_bounded_bytes(path)
    if len(data) >= 84:
        tri_count = struct.unpack_from("<I", data, 80)[0]
        if 84 + tri_count * 50 == len(data) and tri_count > 0:
            if tri_count * 3 > MAX_MESH_VERTICES:
                raise ValueError(f"STL triangle vertex count {tri_count * 3} exceeds limit {MAX_MESH_VERTICES}")
            raw = np.frombuffer(data, dtype=np.dtype([
                ("normal", "<f4", (3,)),
                ("v0", "<f4", (3,)),
                ("v1", "<f4", (3,)),
                ("v2", "<f4", (3,)),
                ("attr", "<u2"),
            ]), offset=84, count=tri_count)
            pos = np.empty((tri_count * 3, 3), dtype=np.float32)
            pos[0::3] = raw["v0"]
            pos[1::3] = raw["v1"]
            pos[2::3] = raw["v2"]
            return _mesh_from_indexed(pos, None, None, scale=scale, center=center)

    lines = data.decode("utf-8", errors="ignore").splitlines()
    if len(lines) > MAX_OBJ_LINES:
        raise ValueError(f"ASCII STL line count {len(lines)} exceeds limit {MAX_OBJ_LINES}")
    verts: list[tuple[float, float, float]] = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) == 4 and parts[0].lower() == "vertex":
            xyz = (float(parts[1]), float(parts[2]), float(parts[3]))
            if not all(math.isfinite(c) for c in xyz):
                raise ValueError("STL vertex contains non-finite coordinates")
            verts.append(xyz)
            if len(verts) > MAX_MESH_VERTICES:
                raise ValueError(f"STL vertex count exceeds limit {MAX_MESH_VERTICES}")
    if len(verts) < 3 or len(verts) % 3 != 0:
        raise ValueError(f"STL file contains no valid triangles: {path}")
    return _mesh_from_indexed(np.asarray(verts, dtype=np.float32), None, None, scale=scale, center=center)


_GLTF_COMPONENT_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_GLTF_INDEX_TYPES = {5121, 5123, 5125}
_GLTF_UV_TYPES = {5121, 5123, 5126}
_GLTF_TYPE_COUNT = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}


def _is_strict_nonneg_int(val) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def _require_index(seq, idx, name: str) -> dict:
    if not isinstance(seq, list):
        raise ValueError(f"GLB {name} table must be a list")
    if not _is_strict_nonneg_int(idx) or idx >= len(seq):
        raise ValueError(f"Invalid GLB {name} index: {idx!r}")
    item = seq[idx]
    if not isinstance(item, dict):
        raise ValueError(f"GLB {name}[{idx}] must be an object")
    return item


def _gltf_accessor_array(
    gltf: dict,
    bin_blob: bytes,
    accessor_index: int,
    decoded_bvs: dict[int, bytes] | None = None,
) -> np.ndarray:
    acc = _require_index(gltf.get("accessors", []), accessor_index, "accessors")
    if "sparse" in acc:
        raise ValueError("Sparse glTF accessors are not supported")
    comp_type = acc.get("componentType")
    acc_type = acc.get("type")
    if comp_type not in _GLTF_COMPONENT_DTYPE:
        raise ValueError(f"Unsupported glTF componentType: {comp_type!r}")
    if acc_type not in _GLTF_TYPE_COUNT:
        raise ValueError(f"Unsupported glTF accessor type: {acc_type!r}")
    dtype = np.dtype(_GLTF_COMPONENT_DTYPE[comp_type])
    comps = _GLTF_TYPE_COUNT[acc_type]
    count = acc.get("count")
    if not _is_strict_nonneg_int(count) or count == 0:
        raise ValueError(f"Invalid glTF accessor count: {count!r}")
    if count * comps > MAX_GLTF_ACCESSOR_ELEMENTS:
        raise ValueError(f"GLB accessor element count {count * comps} exceeds limit {MAX_GLTF_ACCESSOR_ELEMENTS}")

    if "bufferView" not in acc:
        return np.zeros((count, comps), dtype=dtype) if comps > 1 else np.zeros((count,), dtype=dtype)

    bv_idx = acc["bufferView"]
    bv = _require_index(gltf.get("bufferViews", []), bv_idx, "bufferViews")
    if decoded_bvs is not None and bv_idx in decoded_bvs:
        src_blob = decoded_bvs[bv_idx]
        bv_offset = 0
        bv_length = len(src_blob)
    else:
        src_blob = bin_blob
        buf_idx = bv.get("buffer", 0)
        if not _is_strict_nonneg_int(buf_idx) or buf_idx != 0:
            raise ValueError(f"Unsupported glTF buffer index: {buf_idx!r}")
        bv_offset = bv.get("byteOffset", 0)
        bv_length = bv.get("byteLength")

    acc_offset = acc.get("byteOffset", 0)
    raw_stride = bv.get("byteStride", 0)
    for val, label in (
        (bv_offset, "bufferView.byteOffset"),
        (acc_offset, "accessor.byteOffset"),
        (bv_length, "bufferView.byteLength"),
        (raw_stride, "bufferView.byteStride"),
    ):
        if not _is_strict_nonneg_int(val):
            raise ValueError(f"Invalid {label}: {val!r}")

    elem_bytes = dtype.itemsize * comps
    stride = raw_stride if raw_stride != 0 else elem_bytes
    if stride < elem_bytes or (stride % dtype.itemsize) != 0:
        raise ValueError(f"Invalid byteStride {stride} for element size {elem_bytes}")
    offset = bv_offset + acc_offset
    needed = (count - 1) * stride + elem_bytes
    if bv_offset + bv_length > len(src_blob) or acc_offset + needed > bv_length or offset + needed > len(src_blob):
        raise ValueError("GLB accessor exceeds bufferView or BIN chunk bounds")

    if stride == elem_bytes:
        arr = np.frombuffer(src_blob, dtype=dtype, count=count * comps, offset=offset)
        out = arr.reshape((count, comps)).copy() if comps > 1 else arr.copy()
    else:
        out = np.empty((count, comps), dtype=dtype)
        for i in range(count):
            base = offset + i * stride
            out[i] = np.frombuffer(src_blob, dtype=dtype, count=comps, offset=base)
        if comps == 1:
            out = out.reshape(-1)

    if acc.get("normalized", False) and np.issubdtype(out.dtype, np.integer):
        info = np.iinfo(out.dtype)
        if np.issubdtype(out.dtype, np.unsignedinteger):
            out = out.astype(np.float32) / float(info.max)
        else:
            out = np.maximum(out.astype(np.float32) / float(info.max), -1.0)
    return out


def _load_gltf_indices(
    gltf: dict,
    bin_blob: bytes,
    accessor_index: int,
    decoded_bvs: dict[int, bytes] | None = None,
) -> np.ndarray:
    acc = _require_index(gltf.get("accessors", []), accessor_index, "accessors")
    if acc.get("type") != "SCALAR" or acc.get("componentType") not in _GLTF_INDEX_TYPES:
        raise ValueError(
            f"GLB indices accessor must be SCALAR unsigned integer, got type={acc.get('type')!r} componentType={acc.get('componentType')!r}"
        )
    return _gltf_accessor_array(gltf, bin_blob, accessor_index, decoded_bvs=decoded_bvs)


def _load_gltf_uvs(
    gltf: dict,
    bin_blob: bytes,
    accessor_index: int,
    attr_name: str = "TEXCOORD_0",
    decoded_bvs: dict[int, bytes] | None = None,
) -> np.ndarray:
    acc = _require_index(gltf.get("accessors", []), accessor_index, "accessors")
    comp_type = acc.get("componentType")
    if acc.get("type") != "VEC2" or comp_type not in _GLTF_UV_TYPES:
        raise ValueError(
            f"GLB {attr_name} accessor must be VEC2 float/uint8/uint16, got type={acc.get('type')!r} componentType={comp_type!r}"
        )
    raw = _gltf_accessor_array(gltf, bin_blob, accessor_index, decoded_bvs=decoded_bvs)
    if np.issubdtype(raw.dtype, np.integer):
        arr = raw.astype(np.float32)
        if comp_type == 5121:
            arr = arr * (1.0 / 255.0)
        elif comp_type == 5123:
            arr = arr * (1.0 / 65535.0)
    else:
        arr = raw.astype(np.float32)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"GLB {attr_name} contains non-finite values")
    return arr


def _decode_embedded_image_bytes(img_bytes: bytes) -> TextureMap:
    if not img_bytes:
        raise ValueError("GLB embedded image is empty")
    try:
        with Image.open(io.BytesIO(img_bytes)) as im:
            if im.format not in _ALLOWED_GLTF_IMAGE_FORMATS:
                raise ValueError(f"Unsupported GLB image format: {im.format!r}")
            w, h = im.size
            if not (1 <= w <= MAX_TEXTURE_DIMENSION and 1 <= h <= MAX_TEXTURE_DIMENSION):
                raise ValueError(f"GLB texture dimensions {w}x{h} exceed maximum {MAX_TEXTURE_DIMENSION}")
            return TextureMap.from_image(im)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Invalid GLB embedded image data: {exc}") from exc


def _parse_khr_texture_transform(tex_info: dict, label: str) -> tuple[UVTransform | None, int | None]:
    if "extensions" not in tex_info:
        return None, None
    exts = tex_info["extensions"]
    if not isinstance(exts, dict):
        raise ValueError(f"GLB {label}.extensions must be an object")
    if "KHR_texture_transform" not in exts:
        return None, None
    khr = exts["KHR_texture_transform"]
    if not isinstance(khr, dict):
        raise ValueError(f"GLB {label} KHR_texture_transform must be an object")

    raw_off = khr.get("offset", [0.0, 0.0])
    raw_sc = khr.get("scale", [1.0, 1.0])
    raw_rot = khr.get("rotation", 0.0)
    if not isinstance(raw_off, (list, tuple)) or len(raw_off) != 2:
        raise ValueError(f"GLB {label} KHR_texture_transform.offset must have 2 numbers")
    if not isinstance(raw_sc, (list, tuple)) or len(raw_sc) != 2:
        raise ValueError(f"GLB {label} KHR_texture_transform.scale must have 2 numbers")
    uv_xf = UVTransform(offset=raw_off, rotation=raw_rot, scale=raw_sc)

    override_tc = None
    if "texCoord" in khr:
        tc_val = khr["texCoord"]
        if not _is_strict_nonneg_int(tc_val):
            raise ValueError(f"Invalid {label} KHR_texture_transform.texCoord: {tc_val!r}")
        override_tc = tc_val
    return uv_xf, override_tc


def _node_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        raw_m = np.asarray(node["matrix"], dtype=float)
        if raw_m.shape != (16,) or not np.all(np.isfinite(raw_m)):
            raise ValueError("GLB node matrix must be a flat list of 16 finite numbers")
        return raw_m.reshape((4, 4), order="F")
    t = np.asarray(node.get("translation", [0.0, 0.0, 0.0]), dtype=float)
    s = np.asarray(node.get("scale", [1.0, 1.0, 1.0]), dtype=float)
    q = np.asarray(node.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=float)
    if t.shape != (3,) or s.shape != (3,) or q.shape != (4,):
        raise ValueError("GLB node TRS vectors must have lengths (3, 3, 4)")
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(s)) and np.all(np.isfinite(q))):
        raise ValueError("GLB node TRS vectors contain non-finite values")
    q_norm = float(np.linalg.norm(q))
    if not math.isfinite(q_norm) or q_norm < 1e-12:
        raise ValueError("GLB node rotation quaternion must have finite nonzero norm")
    qx, qy, qz, qw = q / q_norm
    rot = np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ], dtype=float)
    mat = np.eye(4, dtype=float)
    mat[:3, :3] = rot @ np.diag(s)
    mat[:3, 3] = t
    return mat



def _parse_khr_lights_punctual_defs(gltf: dict) -> list[dict]:
    if "extensions" not in gltf:
        return []
    root_exts = gltf["extensions"]
    if not isinstance(root_exts, dict):
        raise ValueError("GLB root extensions must be an object")
    if "KHR_lights_punctual" not in root_exts:
        return []
    khr = root_exts["KHR_lights_punctual"]
    if not isinstance(khr, dict):
        raise ValueError("GLB KHR_lights_punctual must be an object")
    raw_lights = khr.get("lights", [])
    if not isinstance(raw_lights, list):
        raise ValueError("GLB KHR_lights_punctual.lights must be a list")
    if len(raw_lights) > MAX_GLTF_LIGHTS:
        raise ValueError(f"GLB KHR_lights_punctual.lights count {len(raw_lights)} exceeds limit {MAX_GLTF_LIGHTS}")

    parsed: list[dict] = []
    half_pi = math.pi / 2.0
    for idx, ldef in enumerate(raw_lights):
        if not isinstance(ldef, dict):
            raise ValueError(f"GLB KHR_lights_punctual.lights[{idx}] must be an object")
        ltype = ldef.get("type")
        if not isinstance(ltype, str) or ltype not in ("directional", "point", "spot"):
            raise ValueError(f"Unsupported GLB KHR_lights_punctual type at index {idx}: {ltype!r}")

        raw_col = ldef.get("color", [1.0, 1.0, 1.0])
        if not isinstance(raw_col, (list, tuple)) or len(raw_col) != 3:
            raise ValueError(f"GLB KHR_lights_punctual.lights[{idx}].color must contain 3 numbers")
        col_vals = []
        for c in raw_col:
            if isinstance(c, bool) or not isinstance(c, (int, float)) or not math.isfinite(float(c)) or float(c) < 0.0:
                raise ValueError(f"GLB KHR_lights_punctual.lights[{idx}].color must be finite and nonnegative")
            col_vals.append(float(c))

        raw_int = ldef.get("intensity", 1.0)
        if isinstance(raw_int, bool) or not isinstance(raw_int, (int, float)) or not math.isfinite(float(raw_int)) or float(raw_int) < 0.0:
            raise ValueError(f"GLB KHR_lights_punctual.lights[{idx}].intensity must be finite and nonnegative")
        intensity = float(raw_int)

        lrange = None
        if "range" in ldef:
            raw_rng = ldef["range"]
            if isinstance(raw_rng, bool) or not isinstance(raw_rng, (int, float)) or not math.isfinite(float(raw_rng)) or float(raw_rng) <= 0.0:
                raise ValueError(f"GLB KHR_lights_punctual.lights[{idx}].range must be finite and strictly positive")
            if ltype in ("point", "spot"):
                lrange = float(raw_rng)

        inner = 0.0
        outer = math.pi / 4.0
        if ltype == "spot":
            if "spot" not in ldef or not isinstance(ldef["spot"], dict):
                raise ValueError(f"GLB KHR_lights_punctual spot light[{idx}] requires a spot object")
            spot_obj = ldef["spot"]
            raw_in = spot_obj.get("innerConeAngle", 0.0)
            raw_out = spot_obj.get("outerConeAngle", math.pi / 4.0)
            if (
                isinstance(raw_in, bool) or not isinstance(raw_in, (int, float)) or not math.isfinite(float(raw_in))
                or isinstance(raw_out, bool) or not isinstance(raw_out, (int, float)) or not math.isfinite(float(raw_out))
            ):
                raise ValueError(f"GLB KHR_lights_punctual.lights[{idx}].spot cone angles must be finite numbers")
            inner = float(raw_in)
            outer = float(raw_out)
            if inner < 0.0 or outer > half_pi + 1e-7 or inner >= outer:
                raise ValueError(
                    f"GLB KHR_lights_punctual.lights[{idx}].spot requires 0 <= innerConeAngle < outerConeAngle <= pi/2"
                )
            outer = min(outer, half_pi)
        elif "spot" in ldef and not isinstance(ldef["spot"], dict):
            raise ValueError(f"GLB KHR_lights_punctual.lights[{idx}].spot must be an object")

        raw_name = ldef.get("name", "")
        if not isinstance(raw_name, str):
            raise ValueError(f"GLB KHR_lights_punctual.lights[{idx}].name must be a string")

        parsed.append({
            "type": ltype,
            "color": (col_vals[0], col_vals[1], col_vals[2]),
            "intensity": intensity,
            "range": lrange,
            "inner_cone_angle": inner,
            "outer_cone_angle": outer,
            "name": raw_name,
        })
    return parsed


def load_glb(
    path: str | Path,
    *,
    scale: float = 1.0,
    center: bool = False,
    y_up_to_z_up: bool = True,
    return_lights: bool = False,
) -> GlbAsset | tuple[GlbAsset, list[PunctualLight]]:
    """Load a binary glTF 2.0 (.glb) asset (including embedded PBR/clearcoat/AO textures & KHR_lights_punctual) into a GlbAsset list of (Mesh, Material) pairs."""
    if not isinstance(return_lights, bool):
        raise ValueError("return_lights must be a bool")
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(float(scale)) or float(scale) <= 0.0:
        raise ValueError(f"scale must be finite and positive, got {scale!r}")
    raw = _read_bounded_bytes(path)
    if len(raw) < 20 or raw[:4] != b"glTF":
        raise ValueError(f"Not a valid binary glTF (.glb) file: {path}")
    version, declared_length = struct.unpack_from("<II", raw, 4)
    if version != 2:
        raise ValueError(f"Unsupported glTF version {version}; expected 2")
    if declared_length != len(raw) or declared_length % 4 != 0:
        raise ValueError(f"GLB header length {declared_length} does not match aligned file size {len(raw)}")

    offset = 12
    gltf: dict | None = None
    bin_blob: bytes | None = None
    chunk_idx = 0
    while offset < len(raw):
        if offset + 8 > len(raw):
            raise ValueError(f"Truncated GLB chunk header at offset {offset}")
        chunk_len, chunk_type = struct.unpack_from("<II", raw, offset)
        offset += 8
        if chunk_len % 4 != 0 or offset + chunk_len > len(raw):
            raise ValueError(f"Truncated or unaligned GLB chunk (len={chunk_len}) at offset {offset}")
        chunk = raw[offset:offset + chunk_len]
        offset += chunk_len
        if chunk_idx == 0 and chunk_type != 0x4E4F534A:
            raise ValueError("GLB first chunk must be JSON")
        if chunk_type == 0x4E4F534A:  # JSON
            if gltf is not None:
                raise ValueError("GLB contains duplicate JSON chunk")
            try:
                parsed = json.loads(chunk.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid GLB JSON chunk: {exc}") from exc
            if not isinstance(parsed, dict):
                raise ValueError("GLB JSON root must be an object")
            gltf = parsed
        elif chunk_type == 0x004E4942:  # BIN
            if bin_blob is not None:
                raise ValueError("GLB contains duplicate BIN chunk")
            bin_blob = chunk
        chunk_idx += 1

    if gltf is None:
        raise ValueError(f"GLB missing JSON chunk: {path}")
    bin_bytes = b"" if bin_blob is None else bin_blob
    decoded_bvs = decode_meshopt_buffer_views(gltf, bin_bytes)

    if "extensionsUsed" in gltf:
        ext_used = gltf["extensionsUsed"]
        if not isinstance(ext_used, list) or not all(isinstance(x, str) for x in ext_used):
            raise ValueError("GLB extensionsUsed must be a list of strings")
    if "extensionsRequired" in gltf:
        ext_req = gltf["extensionsRequired"]
        if not isinstance(ext_req, list) or not all(isinstance(x, str) for x in ext_req):
            raise ValueError("GLB extensionsRequired must be a list of strings")
        for req_name in ext_req:
            if req_name not in SUPPORTED_GLTF_EXTENSIONS:
                raise ValueError(f"Unsupported required glTF extension: {req_name!r}")

    light_defs = _parse_khr_lights_punctual_defs(gltf)

    materials_raw = gltf.get("materials", [])
    textures_raw = gltf.get("textures", [])
    images_raw = gltf.get("images", [])
    if not isinstance(materials_raw, list) or not isinstance(textures_raw, list) or not isinstance(images_raw, list):
        raise ValueError("GLB materials, textures, and images tables must be lists")

    decoded_images: dict[int, TextureMap] = {}
    decoded_materials: dict[int, Material] = {}

    def _image_for(img_idx) -> TextureMap:
        if not _is_strict_nonneg_int(img_idx):
            raise ValueError(f"Invalid GLB image index: {img_idx!r}")
        cached = decoded_images.get(img_idx)
        if cached is not None:
            return cached
        img_def = _require_index(images_raw, img_idx, "images")
        if "bufferView" in img_def:
            bv = _require_index(gltf.get("bufferViews", []), img_def["bufferView"], "bufferViews")
            buf_idx = bv.get("buffer", 0)
            if not _is_strict_nonneg_int(buf_idx) or buf_idx != 0:
                raise ValueError(f"Unsupported glTF image buffer index: {buf_idx!r}")
            bv_offset = bv.get("byteOffset", 0)
            bv_length = bv.get("byteLength")
            if not _is_strict_nonneg_int(bv_offset) or not _is_strict_nonneg_int(bv_length) or bv_length == 0:
                raise ValueError("Invalid GLB image bufferView offset or length")
            if bv_offset + bv_length > len(bin_bytes):
                raise ValueError("GLB image bufferView exceeds BIN chunk bounds")
            raw_img = bin_bytes[bv_offset:bv_offset + bv_length]
        elif "uri" in img_def:
            uri = img_def["uri"]
            if not isinstance(uri, str) or not uri.startswith("data:image/"):
                raise ValueError("External image URIs are not supported in GLB files")
            if len(uri) > MAX_DATA_URI_CHARS or ";base64," not in uri:
                raise ValueError("GLB data URI image must be bounded base64")
            _, b64_payload = uri.split(";base64,", 1)
            try:
                raw_img = base64.b64decode(b64_payload, validate=True)
            except binascii.Error as exc:
                raise ValueError(f"Invalid base64 data URI in GLB image: {exc}") from exc
        else:
            raise ValueError(f"GLB images[{img_idx}] missing bufferView or inline data URI")
        tmap = _decode_embedded_image_bytes(raw_img)
        decoded_images[img_idx] = tmap
        return tmap

    def _texture_for(tex_info, label: str) -> tuple[TextureMap | None, UVTransform | None, int]:
        if tex_info is None:
            return None, None, 0
        if not isinstance(tex_info, dict) or "index" not in tex_info:
            raise ValueError(f"GLB {label} must be an object with an index")
        tex_coord = tex_info.get("texCoord", 0)
        if not _is_strict_nonneg_int(tex_coord):
            raise ValueError(f"Invalid {label}.texCoord: {tex_coord!r}")
        uv_xf, override_tc = _parse_khr_texture_transform(tex_info, label)
        eff_tc = override_tc if override_tc is not None else tex_coord
        tex_def = _require_index(textures_raw, tex_info["index"], "textures")
        if "source" not in tex_def:
            return None, None, 0
        tmap = _image_for(tex_def["source"])
        if eff_tc not in (0, 1):
            return None, None, 0
        return tmap, uv_xf, eff_tc

    def _mat_for(idx) -> Material:
        if idx is None:
            return Material("#b8bec4", roughness=0.5, metallic=0.0)
        if not _is_strict_nonneg_int(idx):
            raise ValueError(f"Invalid GLB material index: {idx!r}")
        if idx >= len(materials_raw):
            return Material("#b8bec4", roughness=0.5, metallic=0.0)
        cached_mat = decoded_materials.get(idx)
        if cached_mat is not None:
            return cached_mat
        m = materials_raw[idx]
        if not isinstance(m, dict):
            raise ValueError(f"GLB materials[{idx}] must be an object")
        pbr = m.get("pbrMetallicRoughness", {})
        if not isinstance(pbr, dict):
            raise ValueError("pbrMetallicRoughness must be an object")
        base_tex, base_uv, base_tc = _texture_for(pbr.get("baseColorTexture"), "baseColorTexture")
        mr_tex, mr_uv, mr_tc = _texture_for(pbr.get("metallicRoughnessTexture"), "metallicRoughnessTexture")
        norm_info = m.get("normalTexture")
        norm_tex, norm_uv, norm_tc = _texture_for(norm_info, "normalTexture")
        norm_scale = 1.0
        if norm_info is not None:
            raw_ns = norm_info.get("scale", 1.0)
            if isinstance(raw_ns, bool) or not isinstance(raw_ns, (int, float)) or not math.isfinite(float(raw_ns)) or float(raw_ns) < 0.0:
                raise ValueError("normalTexture.scale must be finite and nonnegative")
            norm_scale = float(raw_ns)
        em_tex, em_uv, em_tc = _texture_for(m.get("emissiveTexture"), "emissiveTexture")
        occ_info = m.get("occlusionTexture")
        occ_tex, occ_uv, occ_tc = _texture_for(occ_info, "occlusionTexture")
        occ_strength = 1.0
        if occ_info is not None:
            raw_os = occ_info.get("strength", 1.0)
            if isinstance(raw_os, bool) or not isinstance(raw_os, (int, float)) or not math.isfinite(float(raw_os)) or not (0.0 <= float(raw_os) <= 1.0):
                raise ValueError("occlusionTexture.strength must be finite and lie in [0, 1]")
            occ_strength = float(raw_os)

        raw_alpha_mode = m.get("alphaMode", "OPAQUE")
        if not isinstance(raw_alpha_mode, str) or raw_alpha_mode not in ("OPAQUE", "MASK", "BLEND"):
            raise ValueError(f"Unsupported GLB alphaMode: {raw_alpha_mode!r}")
        raw_cutoff = m.get("alphaCutoff", 0.5)
        if isinstance(raw_cutoff, bool) or not isinstance(raw_cutoff, (int, float)) or not math.isfinite(float(raw_cutoff)) or not (0.0 <= float(raw_cutoff) <= 1.0):
            raise ValueError("GLB alphaCutoff must be finite and lie in [0, 1]")
        alpha_cutoff = float(raw_cutoff)

        default_base = [1.0, 1.0, 1.0, 1.0] if base_tex is not None else [0.8, 0.8, 0.8, 1.0]
        default_metal = 1.0 if mr_tex is not None else 0.0
        default_rough = 1.0 if mr_tex is not None else 0.6
        base = pbr.get("baseColorFactor", default_base)
        if not isinstance(base, (list, tuple)) or len(base) < 3:
            raise ValueError("baseColorFactor must contain at least 3 numbers")
        alpha_val = 1.0
        if len(base) >= 4:
            raw_a = base[3]
            if isinstance(raw_a, bool) or not isinstance(raw_a, (int, float)) or not math.isfinite(float(raw_a)) or not (0.0 <= float(raw_a) <= 1.0):
                raise ValueError("baseColorFactor alpha must be finite and lie in [0, 1]")
            alpha_val = float(raw_a)
        raw_metal = pbr.get("metallicFactor", default_metal)
        raw_rough = pbr.get("roughnessFactor", default_rough)
        if isinstance(raw_metal, bool) or not isinstance(raw_metal, (int, float)) or isinstance(raw_rough, bool) or not isinstance(raw_rough, (int, float)):
            raise ValueError("metallicFactor and roughnessFactor must be finite numbers")
        metallic = float(raw_metal)
        roughness = float(raw_rough)
        emissive = m.get("emissiveFactor", [0.0, 0.0, 0.0])
        if (
            not isinstance(emissive, (list, tuple))
            or len(emissive) != 3
            or any(
                isinstance(c, bool)
                or not isinstance(c, (int, float))
                or not math.isfinite(float(c))
                or not (0.0 <= float(c) <= 1.0)
                for c in emissive
            )
        ):
            raise ValueError("emissiveFactor must contain 3 finite numbers in [0, 1]")
        if not (math.isfinite(metallic) and math.isfinite(roughness)):
            raise ValueError("metallicFactor and roughnessFactor must be finite")
        em_vals = [float(c) for c in emissive]
        em_max = max(em_vals)
        em_norm = (em_vals[0] / em_max, em_vals[1] / em_max, em_vals[2] / em_max) if em_max > 1e-7 else None
        em_hex = _linear_rgb_to_hex(em_norm) if em_norm is not None else "#000000"

        coat = 0.0
        coat_rough = 0.08
        cc_tex = cc_rough_tex = cc_norm_tex = None
        cc_uv = cc_rough_uv = cc_norm_uv = None
        cc_tc = cc_rough_tc = cc_norm_tc = 0
        cc_norm_scale = 1.0
        em_strength_mult = 1.0
        ior_val = 1.5
        trans_val = 0.0
        trans_tex = None
        trans_uv = None
        trans_tc = 0
        sheen_col = (0.0, 0.0, 0.0)
        sheen_rough = 0.0
        sheen_col_tex = sheen_rough_tex = None
        sheen_col_uv = sheen_rough_uv = None
        sheen_col_tc = sheen_rough_tc = 0
        spec_val = 1.0
        spec_col = (1.0, 1.0, 1.0)
        spec_tex = spec_col_tex = None
        spec_uv = spec_col_uv = None
        spec_tc = spec_col_tc = 0
        thick_val = 0.0
        thick_tex = None
        thick_uv = None
        thick_tc = 0
        atten_dist = None
        atten_col = (1.0, 1.0, 1.0)
        is_unlit = False
        irid_val = 0.0
        irid_ior = 1.3
        irid_thick_min = 100.0
        irid_thick_max = 400.0
        irid_tex = irid_thick_tex = None
        irid_uv = irid_thick_uv = None
        irid_tc = irid_thick_tc = 0
        aniso_val = 0.0
        aniso_rot = 0.0
        aniso_tex = None
        aniso_uv = None
        aniso_tc = 0
        disp_val = 0.0
        dt_val = 0.0
        dt_col = (1.0, 1.0, 1.0)
        dt_tex = dt_col_tex = None
        dt_uv = dt_col_uv = None
        dt_tc = dt_col_tc = 0

        if "extensions" in m:
            ext = m["extensions"]
            if not isinstance(ext, dict):
                raise ValueError(f"GLB materials[{idx}].extensions must be an object")
            if "KHR_materials_ior" in ext:
                khr_ior = ext["KHR_materials_ior"]
                if not isinstance(khr_ior, dict):
                    raise ValueError("GLB KHR_materials_ior must be an object")
                raw_ior = khr_ior.get("ior", 1.5)
                if isinstance(raw_ior, bool) or not isinstance(raw_ior, (int, float)) or not math.isfinite(float(raw_ior)):
                    raise ValueError("GLB KHR_materials_ior.ior must be a finite number")
                ior_val = float(raw_ior)
                if ior_val != 0.0 and ior_val < 1.0:
                    raise ValueError(f"GLB KHR_materials_ior.ior must be >= 1.0 or 0.0, got {raw_ior!r}")

            if "KHR_materials_transmission" in ext:
                khr_tr = ext["KHR_materials_transmission"]
                if not isinstance(khr_tr, dict):
                    raise ValueError("GLB KHR_materials_transmission must be an object")
                raw_tf = khr_tr.get("transmissionFactor", 0.0)
                if isinstance(raw_tf, bool) or not isinstance(raw_tf, (int, float)) or not math.isfinite(float(raw_tf)) or not (0.0 <= float(raw_tf) <= 1.0):
                    raise ValueError("GLB KHR_materials_transmission.transmissionFactor must be finite and lie in [0, 1]")
                trans_val = float(raw_tf)
                trans_tex, trans_uv, trans_tc = _texture_for(khr_tr.get("transmissionTexture"), "transmissionTexture")

            if "KHR_materials_emissive_strength" in ext:
                es = ext["KHR_materials_emissive_strength"]
                if not isinstance(es, dict):
                    raise ValueError("GLB KHR_materials_emissive_strength must be an object")
                raw_es = es.get("emissiveStrength", 1.0)
                if isinstance(raw_es, bool) or not isinstance(raw_es, (int, float)) or not math.isfinite(float(raw_es)) or float(raw_es) < 0.0:
                    raise ValueError("GLB KHR_materials_emissive_strength.emissiveStrength must be finite and nonnegative")
                em_strength_mult = float(raw_es)

            if "KHR_materials_clearcoat" in ext:
                cc = ext["KHR_materials_clearcoat"]
                if not isinstance(cc, dict):
                    raise ValueError("KHR_materials_clearcoat must be an object")
                raw_cf = cc.get("clearcoatFactor", 0.0)
                if isinstance(raw_cf, bool) or not isinstance(raw_cf, (int, float)) or not math.isfinite(float(raw_cf)) or not (0.0 <= float(raw_cf) <= 1.0):
                    raise ValueError("GLB clearcoatFactor must be finite and lie in [0, 1]")
                coat = float(raw_cf)
                raw_crf = cc.get("clearcoatRoughnessFactor", 0.0)
                if isinstance(raw_crf, bool) or not isinstance(raw_crf, (int, float)) or not math.isfinite(float(raw_crf)) or not (0.0 <= float(raw_crf) <= 1.0):
                    raise ValueError("GLB clearcoatRoughnessFactor must be finite and lie in [0, 1]")
                coat_rough = float(raw_crf)
                cc_tex, cc_uv, cc_tc = _texture_for(cc.get("clearcoatTexture"), "clearcoatTexture")
                cc_rough_tex, cc_rough_uv, cc_rough_tc = _texture_for(cc.get("clearcoatRoughnessTexture"), "clearcoatRoughnessTexture")
                cc_norm_info = cc.get("clearcoatNormalTexture")
                cc_norm_tex, cc_norm_uv, cc_norm_tc = _texture_for(cc_norm_info, "clearcoatNormalTexture")
                if cc_norm_info is not None:
                    raw_cns = cc_norm_info.get("scale", 1.0)
                    if isinstance(raw_cns, bool) or not isinstance(raw_cns, (int, float)) or not math.isfinite(float(raw_cns)) or float(raw_cns) < 0.0:
                        raise ValueError("clearcoatNormalTexture.scale must be finite and nonnegative")
                    cc_norm_scale = float(raw_cns)

            if "KHR_materials_sheen" in ext:
                sh = ext["KHR_materials_sheen"]
                if not isinstance(sh, dict):
                    raise ValueError("GLB KHR_materials_sheen must be an object")
                raw_scf = sh.get("sheenColorFactor", [0.0, 0.0, 0.0])
                if (
                    not isinstance(raw_scf, (list, tuple))
                    or len(raw_scf) != 3
                    or any(
                        isinstance(c, bool)
                        or not isinstance(c, (int, float))
                        or not math.isfinite(float(c))
                        or not (0.0 <= float(c) <= 1.0)
                        for c in raw_scf
                    )
                ):
                    raise ValueError("GLB KHR_materials_sheen.sheenColorFactor must contain 3 finite numbers in [0, 1]")
                sheen_col = (float(raw_scf[0]), float(raw_scf[1]), float(raw_scf[2]))
                raw_srf = sh.get("sheenRoughnessFactor", 0.0)
                if isinstance(raw_srf, bool) or not isinstance(raw_srf, (int, float)) or not math.isfinite(float(raw_srf)) or not (0.0 <= float(raw_srf) <= 1.0):
                    raise ValueError("GLB KHR_materials_sheen.sheenRoughnessFactor must be finite and lie in [0, 1]")
                sheen_rough = float(raw_srf)
                sheen_col_tex, sheen_col_uv, sheen_col_tc = _texture_for(sh.get("sheenColorTexture"), "sheenColorTexture")
                sheen_rough_tex, sheen_rough_uv, sheen_rough_tc = _texture_for(sh.get("sheenRoughnessTexture"), "sheenRoughnessTexture")

            if "KHR_materials_specular" in ext:
                sp = ext["KHR_materials_specular"]
                if not isinstance(sp, dict):
                    raise ValueError("GLB KHR_materials_specular must be an object")
                raw_sf = sp.get("specularFactor", 1.0)
                if isinstance(raw_sf, bool) or not isinstance(raw_sf, (int, float)) or not math.isfinite(float(raw_sf)) or not (0.0 <= float(raw_sf) <= 1.0):
                    raise ValueError("GLB KHR_materials_specular.specularFactor must be finite and lie in [0, 1]")
                spec_val = float(raw_sf)
                raw_spcf = sp.get("specularColorFactor", [1.0, 1.0, 1.0])
                if (
                    not isinstance(raw_spcf, (list, tuple))
                    or len(raw_spcf) != 3
                    or any(
                        isinstance(c, bool)
                        or not isinstance(c, (int, float))
                        or not math.isfinite(float(c))
                        or float(c) < 0.0
                        for c in raw_spcf
                    )
                ):
                    raise ValueError("GLB KHR_materials_specular.specularColorFactor must contain 3 finite nonnegative numbers")
                spec_col = (float(raw_spcf[0]), float(raw_spcf[1]), float(raw_spcf[2]))
                spec_tex, spec_uv, spec_tc = _texture_for(sp.get("specularTexture"), "specularTexture")
                spec_col_tex, spec_col_uv, spec_col_tc = _texture_for(sp.get("specularColorTexture"), "specularColorTexture")

            if "KHR_materials_volume" in ext:
                vol = ext["KHR_materials_volume"]
                if not isinstance(vol, dict):
                    raise ValueError("GLB KHR_materials_volume must be an object")
                raw_th = vol.get("thicknessFactor", 0.0)
                if isinstance(raw_th, bool) or not isinstance(raw_th, (int, float)) or not math.isfinite(float(raw_th)) or float(raw_th) < 0.0:
                    raise ValueError("GLB KHR_materials_volume.thicknessFactor must be finite and nonnegative")
                thick_val = float(raw_th)
                thick_tex, thick_uv, thick_tc = _texture_for(vol.get("thicknessTexture"), "thicknessTexture")
                if "attenuationDistance" in vol and vol["attenuationDistance"] is not None:
                    raw_ad = vol["attenuationDistance"]
                    if isinstance(raw_ad, bool) or not isinstance(raw_ad, (int, float)) or not math.isfinite(float(raw_ad)) or float(raw_ad) <= 0.0:
                        raise ValueError("GLB KHR_materials_volume.attenuationDistance must be a finite positive number")
                    atten_dist = float(raw_ad)
                raw_ac = vol.get("attenuationColor", [1.0, 1.0, 1.0])
                if (
                    not isinstance(raw_ac, (list, tuple))
                    or len(raw_ac) != 3
                    or any(
                        isinstance(c, bool)
                        or not isinstance(c, (int, float))
                        or not math.isfinite(float(c))
                        or not (0.0 <= float(c) <= 1.0)
                        for c in raw_ac
                    )
                ):
                    raise ValueError("GLB KHR_materials_volume.attenuationColor must contain 3 finite numbers in [0, 1]")
                atten_col = (float(raw_ac[0]), float(raw_ac[1]), float(raw_ac[2]))

            if "KHR_materials_unlit" in ext:
                unl = ext["KHR_materials_unlit"]
                if not isinstance(unl, dict):
                    raise ValueError("GLB KHR_materials_unlit must be an object")
                is_unlit = True

            if "KHR_materials_iridescence" in ext:
                ir = ext["KHR_materials_iridescence"]
                if not isinstance(ir, dict):
                    raise ValueError("GLB KHR_materials_iridescence must be an object")
                raw_if = ir.get("iridescenceFactor", 0.0)
                if isinstance(raw_if, bool) or not isinstance(raw_if, (int, float)) or not math.isfinite(float(raw_if)) or not (0.0 <= float(raw_if) <= 1.0):
                    raise ValueError("GLB KHR_materials_iridescence.iridescenceFactor must be finite and lie in [0, 1]")
                irid_val = float(raw_if)
                raw_iior = ir.get("iridescenceIor", 1.3)
                if isinstance(raw_iior, bool) or not isinstance(raw_iior, (int, float)) or not math.isfinite(float(raw_iior)) or float(raw_iior) < 1.0:
                    raise ValueError("GLB KHR_materials_iridescence.iridescenceIor must be finite and >= 1.0")
                irid_ior = float(raw_iior)
                raw_itmin = ir.get("iridescenceThicknessMinimum", 100.0)
                if isinstance(raw_itmin, bool) or not isinstance(raw_itmin, (int, float)) or not math.isfinite(float(raw_itmin)) or float(raw_itmin) < 0.0:
                    raise ValueError("GLB KHR_materials_iridescence.iridescenceThicknessMinimum must be finite and nonnegative")
                irid_thick_min = float(raw_itmin)
                raw_itmax = ir.get("iridescenceThicknessMaximum", 400.0)
                if isinstance(raw_itmax, bool) or not isinstance(raw_itmax, (int, float)) or not math.isfinite(float(raw_itmax)) or float(raw_itmax) < 0.0:
                    raise ValueError("GLB KHR_materials_iridescence.iridescenceThicknessMaximum must be finite and nonnegative")
                irid_thick_max = float(raw_itmax)
                irid_tex, irid_uv, irid_tc = _texture_for(ir.get("iridescenceTexture"), "iridescenceTexture")
                irid_thick_tex, irid_thick_uv, irid_thick_tc = _texture_for(ir.get("iridescenceThicknessTexture"), "iridescenceThicknessTexture")

            if "KHR_materials_anisotropy" in ext:
                an = ext["KHR_materials_anisotropy"]
                if not isinstance(an, dict):
                    raise ValueError("GLB KHR_materials_anisotropy must be an object")
                raw_as = an.get("anisotropyStrength", 0.0)
                if isinstance(raw_as, bool) or not isinstance(raw_as, (int, float)) or not math.isfinite(float(raw_as)) or not (0.0 <= float(raw_as) <= 1.0):
                    raise ValueError("GLB KHR_materials_anisotropy.anisotropyStrength must be finite and lie in [0, 1]")
                aniso_val = float(raw_as)
                raw_ar = an.get("anisotropyRotation", 0.0)
                if isinstance(raw_ar, bool) or not isinstance(raw_ar, (int, float)) or not math.isfinite(float(raw_ar)):
                    raise ValueError("GLB KHR_materials_anisotropy.anisotropyRotation must be a finite number")
                aniso_rot = float(raw_ar)
                aniso_tex, aniso_uv, aniso_tc = _texture_for(an.get("anisotropyTexture"), "anisotropyTexture")

            if "KHR_materials_dispersion" in ext:
                dp = ext["KHR_materials_dispersion"]
                if not isinstance(dp, dict):
                    raise ValueError("GLB KHR_materials_dispersion must be an object")
                raw_dp = dp.get("dispersion", 0.0)
                if isinstance(raw_dp, bool) or not isinstance(raw_dp, (int, float)) or not math.isfinite(float(raw_dp)) or float(raw_dp) < 0.0:
                    raise ValueError("GLB KHR_materials_dispersion.dispersion must be finite and nonnegative")
                disp_val = float(raw_dp)

            if "KHR_materials_diffuse_transmission" in ext:
                dt = ext["KHR_materials_diffuse_transmission"]
                if not isinstance(dt, dict):
                    raise ValueError("GLB KHR_materials_diffuse_transmission must be an object")
                raw_dtf = dt.get("diffuseTransmissionFactor", 0.0)
                if (
                    isinstance(raw_dtf, bool)
                    or not isinstance(raw_dtf, (int, float))
                    or not math.isfinite(float(raw_dtf))
                    or not (0.0 <= float(raw_dtf) <= 1.0)
                ):
                    raise ValueError(
                        "GLB KHR_materials_diffuse_transmission.diffuseTransmissionFactor must be finite and lie in [0, 1]"
                    )
                dt_val = float(raw_dtf)
                raw_dtcf = dt.get("diffuseTransmissionColorFactor", [1.0, 1.0, 1.0])
                if (
                    not isinstance(raw_dtcf, (list, tuple))
                    or len(raw_dtcf) != 3
                    or any(
                        isinstance(c, bool)
                        or not isinstance(c, (int, float))
                        or not math.isfinite(float(c))
                        or not (0.0 <= float(c) <= 1.0)
                        for c in raw_dtcf
                    )
                ):
                    raise ValueError(
                        "GLB KHR_materials_diffuse_transmission.diffuseTransmissionColorFactor must contain 3 finite numbers in [0, 1]"
                    )
                dt_col = (float(raw_dtcf[0]), float(raw_dtcf[1]), float(raw_dtcf[2]))
                dt_tex, dt_uv, dt_tc = _texture_for(dt.get("diffuseTransmissionTexture"), "diffuseTransmissionTexture")
                dt_col_tex, dt_col_uv, dt_col_tc = _texture_for(
                    dt.get("diffuseTransmissionColorTexture"), "diffuseTransmissionColorTexture"
                )

        explicit_uvs = [
            u
            for u in (
                base_uv, mr_uv, norm_uv, em_uv, occ_uv,
                cc_uv, cc_rough_uv, cc_norm_uv, trans_uv,
                sheen_col_uv, sheen_rough_uv, spec_col_uv, spec_uv,
                thick_uv, irid_uv, irid_thick_uv, aniso_uv, dt_uv, dt_col_uv,
            )
            if u is not None
        ]
        shared_uv = explicit_uvs[0] if explicit_uvs and all(u == explicit_uvs[0] for u in explicit_uvs) else UVTransform()

        built = Material(
            _rgb_float_to_hex(base),
            roughness=max(0.0, min(1.0, roughness)),
            metallic=max(0.0, min(1.0, metallic)),
            clearcoat=coat,
            clearcoat_roughness=coat_rough,
            emissive=em_hex,
            emissive_color=em_norm,
            emissive_strength=em_max * em_strength_mult,
            base_texture=base_tex,
            metallic_roughness_texture=mr_tex,
            normal_texture=norm_tex,
            emissive_texture=em_tex,
            normal_scale=norm_scale,
            occlusion_texture=occ_tex,
            occlusion_strength=occ_strength,
            clearcoat_texture=cc_tex,
            clearcoat_roughness_texture=cc_rough_tex,
            clearcoat_normal_texture=cc_norm_tex,
            clearcoat_normal_scale=cc_norm_scale,
            alpha=alpha_val,
            alpha_mode=raw_alpha_mode,
            alpha_cutoff=alpha_cutoff,
            uv_transform=shared_uv,
            base_uv_transform=base_uv if base_tex is not None else None,
            metallic_roughness_uv_transform=mr_uv if mr_tex is not None else None,
            normal_uv_transform=norm_uv if norm_tex is not None else None,
            emissive_uv_transform=em_uv if em_tex is not None else None,
            occlusion_uv_transform=occ_uv if occ_tex is not None else None,
            clearcoat_uv_transform=cc_uv if cc_tex is not None else None,
            clearcoat_roughness_uv_transform=cc_rough_uv if cc_rough_tex is not None else None,
            clearcoat_normal_uv_transform=cc_norm_uv if cc_norm_tex is not None else None,
            base_uv_set=base_tc if base_tex is not None else 0,
            metallic_roughness_uv_set=mr_tc if mr_tex is not None else 0,
            normal_uv_set=norm_tc if norm_tex is not None else 0,
            emissive_uv_set=em_tc if em_tex is not None else 0,
            occlusion_uv_set=occ_tc if occ_tex is not None else 0,
            clearcoat_uv_set=cc_tc if cc_tex is not None else 0,
            clearcoat_roughness_uv_set=cc_rough_tc if cc_rough_tex is not None else 0,
            clearcoat_normal_uv_set=cc_norm_tc if cc_norm_tex is not None else 0,
            ior=ior_val,
            transmission=trans_val,
            transmission_texture=trans_tex,
            transmission_uv_transform=trans_uv if trans_tex is not None else None,
            transmission_uv_set=trans_tc if trans_tex is not None else 0,
            sheen_color=sheen_col,
            sheen_roughness=sheen_rough,
            sheen_color_texture=sheen_col_tex,
            sheen_roughness_texture=sheen_rough_tex,
            sheen_color_uv_transform=sheen_col_uv if sheen_col_tex is not None else None,
            sheen_roughness_uv_transform=sheen_rough_uv if sheen_rough_tex is not None else None,
            sheen_color_uv_set=sheen_col_tc if sheen_col_tex is not None else 0,
            sheen_roughness_uv_set=sheen_rough_tc if sheen_rough_tex is not None else 0,
            specular=spec_val,
            specular_color=spec_col,
            specular_texture=spec_tex,
            specular_color_texture=spec_col_tex,
            specular_uv_transform=spec_uv if spec_tex is not None else None,
            specular_color_uv_transform=spec_col_uv if spec_col_tex is not None else None,
            specular_uv_set=spec_tc if spec_tex is not None else 0,
            specular_color_uv_set=spec_col_tc if spec_col_tex is not None else 0,
            thickness=thick_val,
            thickness_texture=thick_tex,
            thickness_uv_transform=thick_uv if thick_tex is not None else None,
            thickness_uv_set=thick_tc if thick_tex is not None else 0,
            attenuation_distance=atten_dist,
            attenuation_color=atten_col,
            unlit=is_unlit,
            iridescence=irid_val,
            iridescence_ior=irid_ior,
            iridescence_thickness_min=irid_thick_min,
            iridescence_thickness_max=irid_thick_max,
            iridescence_texture=irid_tex,
            iridescence_thickness_texture=irid_thick_tex,
            iridescence_uv_transform=irid_uv if irid_tex is not None else None,
            iridescence_thickness_uv_transform=irid_thick_uv if irid_thick_tex is not None else None,
            iridescence_uv_set=irid_tc if irid_tex is not None else 0,
            iridescence_thickness_uv_set=irid_thick_tc if irid_thick_tex is not None else 0,
            anisotropy=aniso_val,
            anisotropy_rotation=aniso_rot,
            anisotropy_texture=aniso_tex,
            anisotropy_uv_transform=aniso_uv if aniso_tex is not None else None,
            anisotropy_uv_set=aniso_tc if aniso_tex is not None else 0,
            dispersion=disp_val,
            diffuse_transmission=dt_val,
            diffuse_transmission_color=dt_col,
            diffuse_transmission_texture=dt_tex,
            diffuse_transmission_color_texture=dt_col_tex,
            diffuse_transmission_uv_transform=dt_uv if dt_tex is not None else None,
            diffuse_transmission_color_uv_transform=dt_col_uv if dt_col_tex is not None else None,
            diffuse_transmission_uv_set=dt_tc if dt_tex is not None else 0,
            diffuse_transmission_color_uv_set=dt_col_tc if dt_col_tex is not None else 0,
        )
        decoded_materials[idx] = built
        return built

    axis_conv = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=float) if y_up_to_z_up else np.eye(4, dtype=float)

    nodes = gltf.get("nodes", [])
    meshes = gltf.get("meshes", [])
    if not isinstance(nodes, list) or not isinstance(meshes, list):
        raise ValueError("GLB nodes and meshes must be lists")
    collected: list[tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None, Material]] = []
    collected_lights: list[tuple[dict, np.ndarray, np.ndarray]] = []
    total_vertices = 0
    visiting: set[int] = set()
    visits = 0

    def _collect_primitives(
        mesh_def: dict,
        linear: np.ndarray,
        translation: np.ndarray,
        node_weights: list | None = None,
    ) -> None:
        nonlocal total_vertices
        prims = mesh_def.get("primitives", [])
        if not isinstance(prims, list):
            raise ValueError("GLB mesh primitives must be a list")
        morph_weights = node_weights if node_weights is not None else mesh_def.get("weights")
        inv_t: np.ndarray | None = None
        linear_det = 1.0
        checked_inv = False
        for prim in prims:
            if not isinstance(prim, dict):
                raise ValueError("GLB primitive must be an object")
            if prim.get("mode", 4) != 4:  # TRIANGLES only
                continue
            attrs = prim.get("attributes", {})
            if not isinstance(attrs, dict) or "POSITION" not in attrs:
                continue
            prim_exts = prim.get("extensions")
            draco_attrs = (
                decode_draco_primitive(gltf, bin_bytes, prim, decoded_buffer_views=decoded_bvs)
                if isinstance(prim_exts, dict) and "KHR_draco_mesh_compression" in prim_exts
                else None
            )
            if draco_attrs is not None and "POSITION" in draco_attrs:
                pos = draco_attrs["POSITION"].astype(np.float64)
            else:
                pos_acc = _require_index(gltf.get("accessors", []), attrs["POSITION"], "accessors")
                if pos_acc.get("type") != "VEC3":
                    raise ValueError("GLB POSITION accessor must have type VEC3")
                pos = _gltf_accessor_array(gltf, bin_bytes, attrs["POSITION"], decoded_bvs=decoded_bvs).astype(np.float64)
            nrm = None
            if ("NORMAL" in attrs or "TANGENT" in attrs) and not checked_inv:
                checked_inv = True
                det = float(np.linalg.det(linear))
                if math.isfinite(det) and abs(det) > 1e-12:
                    linear_det = det
                    try:
                        cand = np.linalg.inv(linear).T
                        if np.all(np.isfinite(cand)):
                            inv_t = cand
                    except np.linalg.LinAlgError:
                        inv_t = None
            if "NORMAL" in attrs:
                if inv_t is None:
                    raise ValueError("GLB node has singular transform matrix for NORMAL transformation")
                if draco_attrs is not None and "NORMAL" in draco_attrs:
                    nrm = draco_attrs["NORMAL"].astype(np.float64)
                else:
                    nrm_acc = _require_index(gltf.get("accessors", []), attrs["NORMAL"], "accessors")
                    if nrm_acc.get("type") != "VEC3":
                        raise ValueError("GLB NORMAL accessor must have type VEC3")
                    nrm = _gltf_accessor_array(gltf, bin_bytes, attrs["NORMAL"], decoded_bvs=decoded_bvs).astype(np.float64)
                if len(nrm) != len(pos):
                    raise ValueError(f"GLB NORMAL count {len(nrm)} must match POSITION count {len(pos)}")
            # Apply static glTF 2.0 morph targets (node.weights overrides mesh.weights) before world transform
            targets = prim.get("targets")
            if isinstance(targets, list) and targets and isinstance(morph_weights, list) and morph_weights:
                nrm_morphed = False
                for ti, target in enumerate(targets):
                    if ti >= len(morph_weights) or not isinstance(target, dict):
                        break
                    w = float(morph_weights[ti])
                    if abs(w) < 1e-12:
                        continue
                    if "POSITION" in target:
                        dp = _gltf_accessor_array(gltf, bin_bytes, target["POSITION"], decoded_bvs=decoded_bvs).astype(np.float64)
                        if len(dp) == len(pos):
                            pos = pos + w * dp
                    if "NORMAL" in target and nrm is not None:
                        dn = _gltf_accessor_array(gltf, bin_bytes, target["NORMAL"], decoded_bvs=decoded_bvs).astype(np.float64)
                        if len(dn) == len(nrm):
                            nrm = nrm + w * dn
                            nrm_morphed = True
                if nrm_morphed and nrm is not None:
                    nl = np.linalg.norm(nrm, axis=1, keepdims=True)
                    nrm = np.where(nl > 1e-12, nrm / np.maximum(nl, 1e-12), nrm)
            pos_w = (pos @ linear.T + translation).astype(np.float32)
            nrm_w = (nrm @ inv_t.T).astype(np.float32) if nrm is not None else None
            tan_w = None
            if "TANGENT" in attrs:
                if inv_t is None:
                    raise ValueError("GLB node has singular transform matrix for TANGENT transformation")
                if draco_attrs is not None and "TANGENT" in draco_attrs:
                    tan_raw = draco_attrs["TANGENT"].astype(np.float64)
                else:
                    tan_acc = _require_index(gltf.get("accessors", []), attrs["TANGENT"], "accessors")
                    if tan_acc.get("type") != "VEC4" or tan_acc.get("componentType") != 5126:
                        raise ValueError("GLB TANGENT accessor must be VEC4 FLOAT (componentType=5126)")
                    tan_raw = _gltf_accessor_array(gltf, bin_bytes, attrs["TANGENT"], decoded_bvs=decoded_bvs).astype(np.float64)
                if len(tan_raw) != len(pos_w):
                    raise ValueError(f"GLB TANGENT count {len(tan_raw)} must match POSITION count {len(pos_w)}")
                if not np.all(np.isfinite(tan_raw)):
                    raise ValueError("GLB TANGENT contains non-finite values")
                raw_w = tan_raw[:, 3]
                if not np.all(np.abs(np.abs(raw_w) - 1.0) <= 0.1):
                    raise ValueError("GLB TANGENT handedness w must be +1.0 or -1.0")
                txyz_w = tan_raw[:, :3] @ linear.T
                tlens = np.linalg.norm(txyz_w, axis=1, keepdims=True)
                if not np.all(np.isfinite(tlens)) or np.any(tlens[:, 0] < 1e-8):
                    raise ValueError("GLB TANGENT xyz must have nonzero finite length")
                txyz_unit = txyz_w / tlens
                det_sign = -1.0 if linear_det < 0.0 else 1.0
                tw_signed = np.where(raw_w < 0.0, -1.0, 1.0) * det_sign
                tan_w = np.column_stack((txyz_unit, tw_signed)).astype(np.float32)
            uv_w = None
            if "TEXCOORD_0" in attrs:
                if draco_attrs is not None and "TEXCOORD_0" in draco_attrs:
                    uv_w = draco_attrs["TEXCOORD_0"].astype(np.float32)
                else:
                    uv_w = _load_gltf_uvs(gltf, bin_bytes, attrs["TEXCOORD_0"], "TEXCOORD_0", decoded_bvs=decoded_bvs)
                if len(uv_w) != len(pos_w):
                    raise ValueError(f"GLB TEXCOORD_0 count {len(uv_w)} must match POSITION count {len(pos_w)}")
            uv1_w = None
            if "TEXCOORD_1" in attrs:
                if draco_attrs is not None and "TEXCOORD_1" in draco_attrs:
                    uv1_w = draco_attrs["TEXCOORD_1"].astype(np.float32)
                else:
                    uv1_w = _load_gltf_uvs(gltf, bin_bytes, attrs["TEXCOORD_1"], "TEXCOORD_1", decoded_bvs=decoded_bvs)
                if len(uv1_w) != len(pos_w):
                    raise ValueError(f"GLB TEXCOORD_1 count {len(uv1_w)} must match POSITION count {len(pos_w)}")
            if draco_attrs is not None and "__indices__" in draco_attrs:
                idx = draco_attrs["__indices__"]
            elif "indices" in prim:
                idx = _load_gltf_indices(gltf, bin_bytes, prim["indices"], decoded_bvs=decoded_bvs)
            else:
                idx = None
            added = len(idx) if idx is not None else len(pos_w)
            total_vertices += added
            if total_vertices > MAX_MESH_VERTICES:
                raise ValueError(f"GLB total expanded vertex count {total_vertices} exceeds limit {MAX_MESH_VERTICES}")
            mat_inst = _mat_for(prim.get("material"))
            if mat_inst.thickness > 0.0:
                vol_scale = float(abs(linear_det) ** (1.0 / 3.0)) * float(scale)
                if abs(vol_scale - 1.0) > 1e-6:
                    mat_inst = _dc_replace(mat_inst, thickness=mat_inst.thickness * vol_scale)
            collected.append((pos_w, idx, nrm_w, uv_w, uv1_w, tan_w, mat_inst))

    def _visit(node_idx: int, parent_mat: np.ndarray, depth: int = 0) -> None:
        nonlocal visits
        node = _require_index(nodes, node_idx, "nodes")
        if node_idx in visiting:
            raise ValueError(f"GLB node graph contains a cycle at node {node_idx}")
        if depth > MAX_GLTF_DEPTH:
            raise ValueError(f"GLB node hierarchy exceeds maximum depth {MAX_GLTF_DEPTH}")
        visits += 1
        if visits > MAX_GLTF_VISITS:
            raise ValueError(f"GLB node traversal exceeds maximum visits {MAX_GLTF_VISITS}")
        visiting.add(node_idx)
        try:
            world = parent_mat @ _node_matrix(node)
            if not np.all(np.isfinite(world)):
                raise ValueError(f"GLB node {node_idx} world transform overflowed")
            if "mesh" in node:
                mesh_def = _require_index(meshes, node["mesh"], "meshes")
                _collect_primitives(mesh_def, world[:3, :3], world[:3, 3], node_weights=node.get("weights"))
            if "extensions" in node:
                node_exts = node["extensions"]
                if not isinstance(node_exts, dict):
                    raise ValueError(f"GLB nodes[{node_idx}].extensions must be an object")
                if "KHR_lights_punctual" in node_exts:
                    nl_ext = node_exts["KHR_lights_punctual"]
                    if not isinstance(nl_ext, dict) or "light" not in nl_ext:
                        raise ValueError(f"GLB nodes[{node_idx}] KHR_lights_punctual must be an object with a light index")
                    l_idx = nl_ext["light"]
                    if not _is_strict_nonneg_int(l_idx) or l_idx >= len(light_defs):
                        raise ValueError(f"Invalid GLB KHR_lights_punctual light index: {l_idx!r}")
                    if len(collected_lights) >= MAX_GLTF_LIGHTS:
                        raise ValueError(f"GLB instantiated punctual light count exceeds limit {MAX_GLTF_LIGHTS}")
                    raw_emit_dir = world[:3, :3] @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
                    emit_norm = float(np.linalg.norm(raw_emit_dir))
                    if not math.isfinite(emit_norm) or emit_norm < 1e-12:
                        raise ValueError(f"GLB punctual light node {node_idx} has singular transform for light direction")
                    emit_dir = raw_emit_dir / emit_norm
                    light_pos_w = world[:3, 3].astype(np.float64).copy()
                    collected_lights.append((light_defs[l_idx], light_pos_w, emit_dir))
            children = node.get("children", [])
            if not isinstance(children, list):
                raise ValueError(f"GLB node {node_idx} children must be a list")
            for child in children:
                _visit(child, world, depth + 1)
        finally:
            visiting.remove(node_idx)

    if nodes:
        scenes = gltf.get("scenes", [])
        if not isinstance(scenes, list):
            raise ValueError("GLB scenes must be a list")
        if scenes:
            scene_def = _require_index(scenes, gltf.get("scene", 0), "scenes")
            root_indices = scene_def.get("nodes", list(range(len(nodes))))
            if not isinstance(root_indices, list):
                raise ValueError("GLB scene nodes must be a list")
        else:
            root_indices = list(range(len(nodes)))
        for r_idx in root_indices:
            _visit(r_idx, axis_conv, 0)
    else:
        for mesh_idx in range(len(meshes)):
            mesh_def = _require_index(meshes, mesh_idx, "meshes")
            _collect_primitives(mesh_def, axis_conv[:3, :3], np.zeros(3, dtype=float))

    if not collected and not (return_lights and collected_lights):
        raise ValueError(f"GLB contains no triangle primitives: {path}")

    shift = np.zeros(3, dtype=np.float32)
    if center and collected:
        all_p = np.concatenate([c[0] for c in collected], axis=0)
        if not np.all(np.isfinite(all_p)):
            raise ValueError("GLB positions contain non-finite values")
        shift = 0.5 * (all_p.min(axis=0) + all_p.max(axis=0))

    raw_parts: list[tuple[Mesh, Material]] = []
    for pos_w, idx, nrm_w, uv_w, uv1_w, tan_w, mat in collected:
        mesh = _mesh_from_indexed(pos_w - shift, idx, nrm_w, uvs=uv_w, uvs1=uv1_w, tangents=tan_w, scale=scale, center=False)
        raw_parts.append((mesh, mat))

    shift64 = shift.astype(np.float64)
    fscale = float(scale)
    built_lights: list[PunctualLight] = []
    for ldef, lpos_w, ldir_w in collected_lights:
        scaled_pos = (lpos_w - shift64) * fscale
        if not np.all(np.isfinite(scaled_pos)):
            raise ValueError("scaled GLB punctual light position overflowed")
        scaled_range = None
        if ldef["range"] is not None:
            scaled_range = float(ldef["range"]) * fscale
            if not math.isfinite(scaled_range) or scaled_range <= 0.0:
                raise ValueError("scaled GLB punctual light range overflowed")
        built_lights.append(
            PunctualLight(
                type=ldef["type"],
                position=(float(scaled_pos[0]), float(scaled_pos[1]), float(scaled_pos[2])),
                direction=(float(ldir_w[0]), float(ldir_w[1]), float(ldir_w[2])),
                color=ldef["color"],
                intensity=ldef["intensity"],
                range=scaled_range,
                inner_cone_angle=ldef["inner_cone_angle"],
                outer_cone_angle=ldef["outer_cone_angle"],
                name=ldef["name"],
            )
        )

    asset = GlbAsset(raw_parts, lights=tuple(built_lights))
    if return_lights:
        return asset, built_lights
    return asset
