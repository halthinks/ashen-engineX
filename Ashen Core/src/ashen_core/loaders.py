# Added in 2026 by halthinks (ashen-engineX 0.2.0): hardened OBJ, STL, and binary glTF 2.0 (GLB) 3D mesh & embedded texture loaders.
"""Native 3D mesh loaders for Ashen Core (OBJ, STL, GLB)."""
from __future__ import annotations

import base64
import binascii
import io
import json
import math
from pathlib import Path
import struct

import numpy as np
from PIL import Image, UnidentifiedImageError

from .scene import MAX_TEXTURE_DIMENSION, Material, Mesh, TextureMap

MAX_ASSET_FILE_BYTES = 256 * 1024 * 1024  # 256 MiB
MAX_DATA_URI_CHARS = 64 * 1024 * 1024     # 64 MiB
MAX_OBJ_LINES = 5_000_000
MAX_MESH_VERTICES = 10_000_000
MAX_GLTF_ACCESSOR_ELEMENTS = 10_000_000
MAX_GLTF_DEPTH = 64
MAX_GLTF_VISITS = 100_000
_ALLOWED_GLTF_IMAGE_FORMATS = frozenset({"PNG", "JPEG", "WEBP", "BMP", "TGA"})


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


def _mesh_from_indexed(
    positions: np.ndarray,
    indices: np.ndarray | None,
    normals: np.ndarray | None = None,
    *,
    uvs: np.ndarray | None = None,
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
    else:
        if len(pos) % 3 != 0:
            raise ValueError("unindexed triangle positions must be divisible by 3")
        if len(pos) > MAX_MESH_VERTICES:
            raise ValueError(f"triangle vertex count {len(pos)} exceeds limit {MAX_MESH_VERTICES}")
        tri_pos = pos
        nrm = nrm_src
        tri_uv = uv_src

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


def _gltf_accessor_array(gltf: dict, bin_blob: bytes, accessor_index: int) -> np.ndarray:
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

    bv = _require_index(gltf.get("bufferViews", []), acc["bufferView"], "bufferViews")
    buf_idx = bv.get("buffer", 0)
    if not _is_strict_nonneg_int(buf_idx) or buf_idx != 0:
        raise ValueError(f"Unsupported glTF buffer index: {buf_idx!r}")

    bv_offset = bv.get("byteOffset", 0)
    acc_offset = acc.get("byteOffset", 0)
    bv_length = bv.get("byteLength")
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
    if bv_offset + bv_length > len(bin_blob) or acc_offset + needed > bv_length or offset + needed > len(bin_blob):
        raise ValueError("GLB accessor exceeds bufferView or BIN chunk bounds")

    if stride == elem_bytes:
        arr = np.frombuffer(bin_blob, dtype=dtype, count=count * comps, offset=offset)
        return arr.reshape((count, comps)).copy() if comps > 1 else arr.copy()
    out = np.empty((count, comps), dtype=dtype)
    for i in range(count):
        base = offset + i * stride
        out[i] = np.frombuffer(bin_blob, dtype=dtype, count=comps, offset=base)
    return out if comps > 1 else out.reshape(-1)


def _load_gltf_indices(gltf: dict, bin_blob: bytes, accessor_index: int) -> np.ndarray:
    acc = _require_index(gltf.get("accessors", []), accessor_index, "accessors")
    if acc.get("type") != "SCALAR" or acc.get("componentType") not in _GLTF_INDEX_TYPES:
        raise ValueError(
            f"GLB indices accessor must be SCALAR unsigned integer, got type={acc.get('type')!r} componentType={acc.get('componentType')!r}"
        )
    return _gltf_accessor_array(gltf, bin_blob, accessor_index)


def _load_gltf_uvs(gltf: dict, bin_blob: bytes, accessor_index: int) -> np.ndarray:
    acc = _require_index(gltf.get("accessors", []), accessor_index, "accessors")
    comp_type = acc.get("componentType")
    if acc.get("type") != "VEC2" or comp_type not in _GLTF_UV_TYPES:
        raise ValueError(
            f"GLB TEXCOORD_0 accessor must be VEC2 float/uint8/uint16, got type={acc.get('type')!r} componentType={comp_type!r}"
        )
    arr = _gltf_accessor_array(gltf, bin_blob, accessor_index).astype(np.float32)
    if comp_type == 5121:
        arr = arr * (1.0 / 255.0)
    elif comp_type == 5123:
        arr = arr * (1.0 / 65535.0)
    if not np.all(np.isfinite(arr)):
        raise ValueError("GLB TEXCOORD_0 contains non-finite values")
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


def load_glb(path: str | Path, *, scale: float = 1.0, center: bool = False, y_up_to_z_up: bool = True) -> list[tuple[Mesh, Material]]:
    """Load a binary glTF 2.0 (.glb) asset (including embedded PBR/normal/emissive textures) into (Mesh, Material) pairs."""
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

    def _texture_for(tex_info, label: str) -> TextureMap | None:
        if tex_info is None:
            return None
        if not isinstance(tex_info, dict) or "index" not in tex_info:
            raise ValueError(f"GLB {label} must be an object with an index")
        tex_coord = tex_info.get("texCoord", 0)
        if not _is_strict_nonneg_int(tex_coord):
            raise ValueError(f"Invalid {label}.texCoord: {tex_coord!r}")
        tex_def = _require_index(textures_raw, tex_info["index"], "textures")
        if "source" not in tex_def:
            return None
        tmap = _image_for(tex_def["source"])
        return tmap if tex_coord == 0 else None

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
        base_tex = _texture_for(pbr.get("baseColorTexture"), "baseColorTexture")
        mr_tex = _texture_for(pbr.get("metallicRoughnessTexture"), "metallicRoughnessTexture")
        norm_info = m.get("normalTexture")
        norm_tex = _texture_for(norm_info, "normalTexture")
        norm_scale = 1.0
        if norm_info is not None:
            raw_ns = norm_info.get("scale", 1.0)
            if isinstance(raw_ns, bool) or not isinstance(raw_ns, (int, float)) or not math.isfinite(float(raw_ns)) or float(raw_ns) < 0.0:
                raise ValueError("normalTexture.scale must be finite and nonnegative")
            norm_scale = float(raw_ns)
        em_tex = _texture_for(m.get("emissiveTexture"), "emissiveTexture")
        occ_info = m.get("occlusionTexture")
        occ_tex = _texture_for(occ_info, "occlusionTexture")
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
        metallic = float(pbr.get("metallicFactor", default_metal))
        roughness = float(pbr.get("roughnessFactor", default_rough))
        emissive = m.get("emissiveFactor", [0.0, 0.0, 0.0])
        if len(emissive) < 3 or not all(math.isfinite(float(c)) for c in emissive[:3]):
            raise ValueError("emissiveFactor must contain 3 finite numbers")
        if not (math.isfinite(metallic) and math.isfinite(roughness)):
            raise ValueError("metallicFactor and roughnessFactor must be finite")
        em_vals = [max(0.0, float(c)) for c in emissive[:3]]
        em_max = max(em_vals)
        em_hex = _rgb_float_to_hex([c / em_max for c in em_vals]) if em_max > 1e-4 else "#000000"
        coat = 0.0
        ext = m.get("extensions", {})
        if isinstance(ext, dict) and "KHR_materials_clearcoat" in ext:
            cc = ext["KHR_materials_clearcoat"]
            if not isinstance(cc, dict):
                raise ValueError("KHR_materials_clearcoat must be an object")
            coat = float(cc.get("clearcoatFactor", 0.0))
            if not math.isfinite(coat):
                raise ValueError("clearcoatFactor must be finite")
        built = Material(
            _rgb_float_to_hex(base),
            roughness=max(0.0, min(1.0, roughness)),
            metallic=max(0.0, min(1.0, metallic)),
            clearcoat=max(0.0, min(1.0, coat)),
            emissive=em_hex,
            emissive_strength=em_max,
            base_texture=base_tex,
            metallic_roughness_texture=mr_tex,
            normal_texture=norm_tex,
            emissive_texture=em_tex,
            normal_scale=norm_scale,
            occlusion_texture=occ_tex,
            occlusion_strength=occ_strength,
            alpha=alpha_val,
            alpha_mode=raw_alpha_mode,
            alpha_cutoff=alpha_cutoff,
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
    collected: list[tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None, Material]] = []
    total_vertices = 0
    visiting: set[int] = set()
    visits = 0

    def _collect_primitives(mesh_def: dict, linear: np.ndarray, translation: np.ndarray) -> None:
        nonlocal total_vertices
        prims = mesh_def.get("primitives", [])
        if not isinstance(prims, list):
            raise ValueError("GLB mesh primitives must be a list")
        inv_t: np.ndarray | None = None
        checked_inv = False
        for prim in prims:
            if not isinstance(prim, dict):
                raise ValueError("GLB primitive must be an object")
            if prim.get("mode", 4) != 4:  # TRIANGLES only
                continue
            attrs = prim.get("attributes", {})
            if not isinstance(attrs, dict) or "POSITION" not in attrs:
                continue
            pos_acc = _require_index(gltf.get("accessors", []), attrs["POSITION"], "accessors")
            if pos_acc.get("type") != "VEC3":
                raise ValueError("GLB POSITION accessor must have type VEC3")
            pos = _gltf_accessor_array(gltf, bin_bytes, attrs["POSITION"]).astype(np.float64)
            pos_w = (pos @ linear.T + translation).astype(np.float32)
            nrm_w = None
            if "NORMAL" in attrs:
                if not checked_inv:
                    checked_inv = True
                    det = float(np.linalg.det(linear))
                    if math.isfinite(det) and abs(det) > 1e-12:
                        try:
                            cand = np.linalg.inv(linear).T
                            if np.all(np.isfinite(cand)):
                                inv_t = cand
                        except np.linalg.LinAlgError:
                            inv_t = None
                if inv_t is None:
                    raise ValueError("GLB node has singular transform matrix for NORMAL transformation")
                nrm_acc = _require_index(gltf.get("accessors", []), attrs["NORMAL"], "accessors")
                if nrm_acc.get("type") != "VEC3":
                    raise ValueError("GLB NORMAL accessor must have type VEC3")
                nrm = _gltf_accessor_array(gltf, bin_bytes, attrs["NORMAL"]).astype(np.float64)
                nrm_w = (nrm @ inv_t.T).astype(np.float32)
            uv_w = None
            if "TEXCOORD_0" in attrs:
                uv_w = _load_gltf_uvs(gltf, bin_bytes, attrs["TEXCOORD_0"])
                if len(uv_w) != len(pos_w):
                    raise ValueError(f"GLB TEXCOORD_0 count {len(uv_w)} must match POSITION count {len(pos_w)}")
            idx = _load_gltf_indices(gltf, bin_bytes, prim["indices"]) if "indices" in prim else None
            added = len(idx) if idx is not None else len(pos_w)
            total_vertices += added
            if total_vertices > MAX_MESH_VERTICES:
                raise ValueError(f"GLB total expanded vertex count {total_vertices} exceeds limit {MAX_MESH_VERTICES}")
            collected.append((pos_w, idx, nrm_w, uv_w, _mat_for(prim.get("material"))))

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
                _collect_primitives(mesh_def, world[:3, :3], world[:3, 3])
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

    if not collected:
        raise ValueError(f"GLB contains no triangle primitives: {path}")

    shift = np.zeros(3, dtype=np.float32)
    if center:
        all_p = np.concatenate([c[0] for c in collected], axis=0)
        if not np.all(np.isfinite(all_p)):
            raise ValueError("GLB positions contain non-finite values")
        shift = 0.5 * (all_p.min(axis=0) + all_p.max(axis=0))

    parts: list[tuple[Mesh, Material]] = []
    for pos_w, idx, nrm_w, uv_w, mat in collected:
        mesh = _mesh_from_indexed(pos_w - shift, idx, nrm_w, uvs=uv_w, scale=scale, center=False)
        parts.append((mesh, mat))
    return parts
